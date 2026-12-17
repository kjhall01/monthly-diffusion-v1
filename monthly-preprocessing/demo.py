"""Run with 'python demo.py'. Uses synthetic ocean fields and only the CPU."""

from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from monthly_diffusion import Preprocessor

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ocean" / "preprocessor.yaml"


def example_ocean():
    """Nine months, two land points and one missing mixed-layer observation."""
    rng = np.random.default_rng(42)
    coords = {
        "time": np.arange("2000-01", "2000-10", dtype="datetime64[M]"),
        "lat": [-60.0, 0.0, 60.0],
        "lon": [0.0, 90.0, 180.0, 270.0],
    }
    dims = ("time", "lat", "lon")
    ds = xr.Dataset(coords=coords)
    # Offsets, ranges and units only set the scale of the synthetic examples.
    fields = {
        "sst": (0, 28, "degrees C"),
        "ssh": (-1, 2, "m"),
        "sss": (32, 4, "psu"),
        "sic": (0, 1, "dimensionless"),
        "mld": (5, 60, "m"),
        "d20": (20, 100, "m"),
        "ohc300": (1e9, 1e10, "J m^-2"),
        "ohc700_minus_ohc300": (1e9, 1e10, "J m^-2"),
    }
    for name, (offset, span, units) in fields.items():
        x = offset + span * rng.random((9, 3, 4))
        x[:, 0, :2] = np.nan
        ds[name] = (dims, x.astype("float32"), {"units": units})
    ds["mld"][2, 1, 1] = np.nan
    ds["sic"][:, 2, 1] = 1.0
    ds["sic"][:, 1, 2] = 0.0
    return ds


def main():
    ds = example_ocean()
    train, val = ds.isel(time=slice(0, 6)), ds.isel(time=slice(6, None))
    pr = Preprocessor.from_config(train, CONFIG)
    print("Channel order", pr.variables)

    # Fit once. Keep original physical targets, including exact zeros and ones.
    x = pr.to_graph(train)
    z = pr.scale(pr.apply_transforms(x))
    print("Graph, weights, masks", x.shape, pr.lat_weights.shape, pr.valid_mask.shape)

    # No xarray operations in the batch loop. A scalar bias stands in for a model.
    loader = DataLoader(TensorDataset(x, z), batch_size=2)
    bias = nn.Parameter(torch.tensor(0.1))
    for physical, standardized in loader:
        wet = pr.node_mask(standardized)  # pass this to the encoder and decoder
        prediction = standardized.nan_to_num() + bias
        mse = pr.weighted_mse(prediction, standardized)
        mse.mean().backward()
        with torch.no_grad():
            restored = pr.invert_transforms(pr.invert_scale(prediction))
            rmse = pr.weighted_mse(restored, physical).sqrt()
        print("Wet cells", wet.sum(1).tolist(), "mean standardized MSE", mse.mean().item())
        print("Physical RMSE", dict(zip(pr.variables, rmse.tolist())))
        bias.grad = None

    # A parent nn.Module saves the fitted buffers and metadata automatically.
    parent = nn.Module()
    parent.preprocessor = pr
    checkpoint = BytesIO()
    torch.save(parent.state_dict(), checkpoint)
    checkpoint.seek(0)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    loaded = Preprocessor.from_state_dict(state, prefix="preprocessor.")

    # Validation uses training statistics. Supply the times of the output samples.
    x_val = loaded.to_graph(val)
    z_val = loaded.scale(loaded.apply_transforms(x_val))
    x_restored = loaded.invert_transforms(loaded.invert_scale(z_val))
    output = loaded.to_xarray(x_restored, time=val.time)
    print(output)


if __name__ == "__main__":
    main()
