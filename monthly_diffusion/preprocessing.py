"""Fitted preprocessing for one component on a rectilinear latitude/longitude grid.

Only fitting, to_graph and to_xarray touch xarray. All other data operations use
dense [batch, grid node, variable] tensors with longitude varying fastest.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import xarray as xr
import yaml
from torch import Tensor, nn


# Pointwise transforms. Each class reports the constructor options needed to reload it.

class Identity(nn.Module):
    def forward(self, x):
        return x

    def inverse(self, y):
        return y

    def get_config(self):
        return {"transform": "identity"}


class InverseSoftplus(nn.Module):
    def __init__(self, scale=1.0, eps=1e-6):
        super().__init__()
        self.scale, self.eps = float(scale), float(eps)
        if not (0 < self.scale < np.inf and 0 < self.eps < np.inf):
            raise ValueError("scale and eps must be positive and finite")

    def forward(self, x):
        y = (x / self.scale).clamp_min(self.eps)
        return y + torch.log(-torch.expm1(-y))

    def inverse(self, y):
        return self.scale * F.softplus(y)

    def get_config(self):
        return {"transform": "inverse_softplus", "scale": self.scale, "eps": self.eps}


class Logit(nn.Module):
    def __init__(self, eps=1e-4):
        super().__init__()
        self.eps = float(eps)
        if not 0 < self.eps < 0.5:
            raise ValueError("Logit requires 0 < eps < 0.5")

    def forward(self, x):
        # Clamp each tail separately. At x=1 this avoids rounding 1-eps
        # to a low-precision number and then subtracting it from 1.
        x = x.clamp(0, 1)
        p = x.clamp(self.eps, 1 - self.eps)
        q = (1 - x).clamp(self.eps, 1 - self.eps)
        return p.log() - q.log()

    def inverse(self, y):
        return torch.sigmoid(y)

    def get_config(self):
        return {"transform": "logit", "eps": self.eps}


class Log1p(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = float(scale)
        if not 0 < self.scale < np.inf:
            raise ValueError("scale must be positive and finite")

    def forward(self, x):
        return torch.log1p(x / self.scale)

    def inverse(self, y):
        return self.scale * torch.expm1(y)

    def get_config(self):
        return {"transform": "log1p", "scale": self.scale}


TRANSFORMS = {
    "identity": Identity,
    "inverse_softplus": InverseSoftplus,
    "logit": Logit,
    "log1p": Log1p,
}


def _transform(spec):
    if isinstance(spec, nn.Module):
        return spec
    if isinstance(spec, str):
        spec = {"transform": spec}
    kwargs = dict(spec)
    name = kwargs.pop("transform", None)
    if name not in TRANSFORMS:
        raise ValueError(f"Unknown transform {name!r}. Choose from {tuple(TRANSFORMS)}")
    return TRANSFORMS[name](**kwargs)


class _ConfigLoader(yaml.SafeLoader):
    """Reject duplicate YAML keys before a variable is silently overwritten."""

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate YAML key in mapping at line {node.start_mark.line + 1}")
        return mapping


def _attrs(attrs):
    """Keep NetCDF attributes compatible with torch.load(weights_only=True)."""
    return {
        k: np.asarray(v).tolist() if isinstance(v, (np.ndarray, np.generic)) else v
        for k, v in attrs.items()
    }


def _grid(ds):
    axes = []
    for name in ("lat", "lon"):
        if name not in ds.coords or ds[name].dims != (name,):
            raise ValueError(f"Expected a one-dimensional {name!r} coordinate")
        axis = ds[name].to_numpy()
        if not np.isfinite(axis).all() or not axis.size or np.unique(axis).size != axis.size:
            raise ValueError(f"Expected distinct, finite {name} coordinates")
        if name == "lat" and (np.abs(axis) > 90).any():
            raise ValueError("Expected latitude in degrees between -90 and 90")
        axes.append(axis)
    return tuple(axes)


def _field(ds, name):
    """Read one variable, allowing any input dimension order."""
    field = ds[name].transpose("time", "lat", "lon")
    return torch.from_numpy(np.ascontiguousarray(field.to_numpy()))


class Preprocessor(nn.Module):
    """Fit once on training months. Variable order is the order in transforms.

    center, std, valid_mask, lat_weights and statics are persistent PyTorch buffers.
    Coordinates and attributes stay on the host for exact xarray reconstruction.
    """

    def __init__(
        self,
        train_ds: xr.Dataset,
        transforms: Mapping,
        centering: str = "zonal",
        scaling: str = "residual_global",
        *,
        node_mask_variable: str | None = None,
        statics: xr.Dataset | None = None,
    ):
        super().__init__()
        self._configure(transforms, centering, scaling, node_mask_variable)
        self.lat, self.lon = (a.copy() for a in _grid(train_ds))
        self.attrs = {v: _attrs(train_ds[v].attrs) for v in self.variables}
        self.register_buffer("statics", None)
        self.topo_mean = self.topo_std = None
        if statics is not None:
            self._fit_statics(statics)
        elif "phi_s" in train_ds or "lsm" in train_ds:
            self._fit_statics(train_ds)
        self._fit(train_ds)

    def _configure(self, variables, centering, scaling, node_mask_variable):
        if centering not in ("zonal", "gridpoint"):
            raise ValueError(f"Unknown centering method: {centering}")

        if scaling != "residual_global":
            raise ValueError(f"Unknown scaling method: {scaling}")
        if not isinstance(variables, Mapping) or not variables:
            raise ValueError("Supply an ordered mapping of variables to transforms")
        self.centering = centering
        self.scaling = scaling
        self.transforms = nn.ModuleDict({v: _transform(s) for v, s in variables.items()})
        self.variables = tuple(self.transforms)
        if node_mask_variable is not None and node_mask_variable not in self.variables:
            raise ValueError(f"Missing node mask variable {node_mask_variable!r}")
        self.node_mask_variable = node_mask_variable

    @classmethod
    def from_config(cls, train_ds, config, *, statics=None):
        """Read one YAML or mapping. By default phi_s and lsm come from train_ds."""
        if isinstance(config, (str, Path)):
            config = yaml.load(Path(config).read_text(encoding="utf-8"), Loader=_ConfigLoader)
        if not isinstance(config, Mapping) or "variables" not in config:
            raise ValueError("Expected one component config with a variables mapping")
        options = dict(config)
        variables = options.pop("variables")
        return cls(train_ds, transforms=variables, statics=statics, **options)

    def _check_grid(self, ds):
        lat, lon = _grid(ds)
        if not (np.array_equal(lat, self.lat) and np.array_equal(lon, self.lon)):
            raise ValueError("Input grid or coordinate order differs from the training grid")

    def _fit_statics(self, ds):
        """Keep standardized surface geopotential and unscaled land fraction."""
        self._check_grid(ds)

        def field(name):
            if name not in ds:
                raise ValueError(f"Missing static field {name!r}. Supply both phi_s and lsm.")
            a = ds[name]
            if "time" in a.dims:
                first = a.isel(time=0, drop=True)
                if not bool((a == first).all().compute()):
                    raise ValueError(f"{name} must be constant in time")
                a = first
            values = a.transpose("lat", "lon").to_numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite static values in {name}")
            return values

        topo, land = field("phi_s"), field("lsm")
        self.topo_mean = float(topo.mean())
        self.topo_std = max(float(topo.std()), 1e-6)
        topo = (topo - self.topo_mean) / self.topo_std
        fields = np.stack([topo, land], axis=-1).astype("float32")
        self.statics = torch.from_numpy(fields).reshape(1, -1, 2)

    @torch.no_grad()
    def _fit(self, ds):
        # Work one field at a time in float64. Keep only float32 statistics.
        centers, scales, masks = [], [], []
        for name, transform in self.transforms.items():
            raw = _field(ds, name).double()
            valid = torch.isfinite(raw)
            if not valid.any():
                raise ValueError(f"No finite training data for {name}")
            x = transform(raw.masked_fill(~valid, torch.nan))
            if (valid & ~torch.isfinite(x)).any():
                raise ValueError(f"Transform produced nonfinite training values for {name}")

            if self.centering == "zonal":
                center = torch.nanmean(x, dim=(0, 2))[:, None]
                center = center.expand_as(x[0])

            elif self.centering == "gridpoint":
                center = torch.nanmean(x, dim=0)

            else:
                raise ValueError(f"Unknown centering method: {self.centering}")

            center = center.nan_to_num(0.0)
            residual = x - center
            
            # Area weighting belongs in the loss. This is the population std.
            std = residual[valid].std(correction=0).clamp_min(1e-6)

            centers.append(center.flatten().float())
            scales.append(std.float())
            masks.append(valid.any(dim=0).flatten())

        lat = torch.as_tensor(self.lat.copy(), dtype=torch.float32)
        weights = torch.deg2rad(lat).cos().clamp_min(0).repeat_interleave(len(self.lon))
        self.register_buffer("lat_weights", weights[None, :, None])       # [1,N,1]
        self.register_buffer("valid_mask", torch.stack(masks, -1)[None])  # [1,N,C]
        self.register_buffer("center", torch.stack(centers, -1)[None])   # [1,N,C]
        self.register_buffer("std", torch.stack(scales)[None, None, :])  # [1,1,C]

    # The two xarray boundaries. Neither applies a transform or standardization.

    def to_graph(self, ds: xr.Dataset) -> Tensor:
        """Pack physical fields in channel order. Preserve missing cells as NaNs."""
        self._check_grid(ds)
        shape = (ds.sizes["time"], len(self.lat), len(self.lon), len(self.variables))
        fields = torch.empty(shape, dtype=torch.float32)
        for i, name in enumerate(self.variables):
            fields[..., i] = _field(ds, name)
        fields.masked_fill_(~torch.isfinite(fields), torch.nan)
        return fields.flatten(1, 2).to(self.center)

    def _check_shape(self, x):
        if x.ndim != 3 or x.shape[1:] != self.center.shape[1:]:
            raise ValueError(f"Expected [batch, {self.center.size(1)}, {len(self.variables)}]")

    def to_xarray(self, x: Tensor, *, time=None) -> xr.Dataset:
        """Unpack physical values, restoring the grid, variable names and attributes."""
        self._check_shape(x)
        if time is None:
            time = np.arange(len(x))
        if len(time) != len(x):
            raise ValueError("Pass one time coordinate per sample")
        shape = (len(x), len(self.lat), len(self.lon), len(self.variables))
        grid = x.detach().cpu().reshape(shape).numpy()
        dims = ("time", "lat", "lon")
        return xr.Dataset(
            {v: (dims, grid[..., i], self.attrs[v]) for i, v in enumerate(self.variables)},
            coords={"time": time, "lat": self.lat, "lon": self.lon},
        )

    # All operations below run on the tensor device, including during training.

    def apply_transforms(self, x: Tensor) -> Tensor:
        self._check_shape(x)
        return torch.stack([f(x[..., i]) for i, f in enumerate(self.transforms.values())], -1)

    def invert_transforms(self, y: Tensor, *, mask=True) -> Tensor:
        """Restore physical units and, by default, missing training support."""
        self._check_shape(y)
        fields = [f.inverse(y[..., i]) for i, f in enumerate(self.transforms.values())]
        x = torch.stack(fields, -1)
        return x.masked_fill(~self.valid_mask, torch.nan) if mask else x

    def scale(self, y: Tensor) -> Tensor:
        """Standardize transformed fields."""
        self._check_shape(y)
        return (y - self.center) / self.std

    def invert_scale(self, z: Tensor) -> Tensor:
        """Return to transformed units. Nonlinear transforms still apply."""
        self._check_shape(z)
        return z * self.std + self.center

    def node_mask(self, x: Tensor | None = None) -> Tensor | None:
        """Graph support from one variable. Use fitted support for free rollouts."""
        if self.node_mask_variable is None:
            return None
        i = self.variables.index(self.node_mask_variable)
        if x is None:
            return self.valid_mask[..., i]
        self._check_shape(x)
        return torch.isfinite(x[..., i])

    def weighted_mse(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Cosine-weight each sample and channel separately, then average samples."""
        self._check_shape(target)
        if prediction.shape != target.shape:
            raise ValueError("Prediction and target shapes must match")
        valid = self.valid_mask & torch.isfinite(target)
        weights = self.lat_weights * valid
        denominator = weights.sum(dim=1)
        if (denominator <= 0).any():
            raise ValueError("A sample and variable have no valid area")
        # Mask before squaring so missing targets have zero gradient. A NaN
        # prediction on a valid target must remain visible in the loss.
        error = torch.where(valid, prediction - target, 0.0)
        return ((weights * error.square()).sum(dim=1) / denominator).mean(dim=0)

    # Checkpoint metadata travels with the buffers, including inside a parent AE.

    def get_config(self):
        return {
            "centering": self.centering,
            "scaling": self.scaling,
            "node_mask_variable": self.node_mask_variable,
            "variables": {v: f.get_config() for v, f in self.transforms.items()},
        }

    def get_extra_state(self):
        return {
            "config": self.get_config(),
            "attrs": self.attrs,
            "topo_mean": self.topo_mean,
            "topo_std": self.topo_std,
            "lat": self.lat.tolist(),
            "lon": self.lon.tolist(),
        }

    def set_extra_state(self, state):
        cfg = state["config"]
        if tuple(cfg["variables"]) != self.variables or cfg != self.get_config():
            raise ValueError("Checkpoint channel order or transforms differ")
        self.lat, self.lon = np.asarray(state["lat"]), np.asarray(state["lon"])
        self.attrs = state["attrs"]
        self.topo_mean = state.get("topo_mean")
        self.topo_std = state.get("topo_std")

    @classmethod
    def from_state_dict(cls, state, *, prefix=""):
        """Restore without training data. For ae.state_dict(), use prefix='preprocessor.'."""
        data = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        if "_extra_state" not in data:
            raise ValueError(f"No fitted preprocessor found with prefix {prefix!r}")
        # Recreate module structure without calling the fitting constructor.
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj._configure(**data["_extra_state"]["config"])
        for name in ("center", "std", "valid_mask", "lat_weights"):
            obj.register_buffer(name, torch.empty_like(data[name]))
        obj.register_buffer("statics", torch.empty_like(data["statics"]) if "statics" in data else None)
        obj.load_state_dict(data)
        return obj
