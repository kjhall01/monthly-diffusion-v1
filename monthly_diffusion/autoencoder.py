"""Conditional spherical VAE for one component. Inputs and outputs are standardized.

    mu, log_var = ae.encode(x, month, co2)
    z = mu + torch.exp(0.5 * log_var) * torch.randn_like(log_var)
    xhat = ae.decode(z, month, co2)

Both directions require month features [sin, cos] and log(CO2 ppm / 280).
Neither direction stores a batch for the other.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
import yaml
from torch import Tensor, nn

from .ecc import ECC, FixedTransfer, Neighborhood
from .mesh import build_mesh_hierarchy, make_equiangular_grid_from_xarray
from .preprocessing import Preprocessor, _ConfigLoader

ACTIVATIONS = {"silu": nn.SiLU, "gelu": nn.GELU, "relu": nn.ReLU}


def _mlp(inputs, hidden, outputs, activation):
    layers = []
    for size in hidden:
        layers.extend([nn.Linear(inputs, size), activation()])
        inputs = size
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


def _zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)


class FiLM(nn.Module):
    """Shared across encoder and decoder at the same resolution."""

    def __init__(self, width, static_hidden, month_hidden, co2_hidden, activation):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.static = _mlp(2, static_hidden, 2 * width, activation)
        self.month = _mlp(2, month_hidden, 2 * width, activation)
        self.co2 = _mlp(1, co2_hidden, width, activation)
        self.activation = activation()
        for network in (self.static, self.month, self.co2):
            _zero(network[-1])
        self.register_buffer("geography", None, persistent=False)

    def modulation(self, month, co2):
        # Evaluate each learned projection once per level and forward pass.
        gain_s, shift_s = self.static(self.geography).chunk(2, dim=-1)
        gain_m, shift_m = self.month(month).chunk(2, dim=-1)
        return 1 + gain_s + gain_m[:, None], shift_s, shift_m[:, None], self.co2(co2)[:, None]

    def forward(self, h, modulation):
        gain, shift_s, shift_m, shift_co2 = modulation
        h = self.norm(h) * gain + shift_s + shift_m
        return self.activation(h) + shift_co2


class MeshStage(nn.Module):
    """One change of resolution and the refiners on its associated mesh."""

    def __init__(self, mapping, adjacency, width, count, kernel_width, activation,
                 *, bucketed=False):
        super().__init__()
        self.fixed = FixedTransfer(mapping)
        self.edges = Neighborhood(mapping, bucketed=bucketed)
        self.correction = ECC(width, self.edges.edge_channels, width, activation)
        _zero(self.correction.output)
        self.refiners = nn.ModuleList(
            ECC(width, adjacency.edge_channels, kernel_width, activation)
            for _ in range(count)
        )

    def transfer(self, h, conditioned, source_mask, target_mask):
        fixed = self.fixed(h, source_mask, target_mask)
        update = self.correction(conditioned, self.edges, source_mask, target_mask)
        return fixed + update

    def refine(self, h, neighbors, mask, film, modulation):
        for block in self.refiners:
            h = block(film(h, modulation), neighbors, mask, mask, skip=h)
        return h


def _mesh(preprocessor, levels, rotation, mesh):
    grid = make_equiangular_grid_from_xarray(preprocessor.lat, preprocessor.lon, name="grid")
    if mesh is None:
        return build_mesh_hierarchy(
            grid=grid, nlat=len(preprocessor.lat), nlon=len(preprocessor.lon),
            mesh_levels=levels, rotation_degrees=rotation,
        )
    if (mesh.mesh_levels != levels or mesh.rotation != rotation
            or mesh.grid.metadata["shape"] != grid.metadata["shape"]
            or not torch.equal(mesh.grid.xyz, grid.xyz)):
        raise ValueError("Shared mesh must match the grid, level order and rotation")
    return mesh


class Autoencoder(nn.Module):
    """One conditional VAE. The attached preprocessor owns the physical grid and statics."""

    def __init__(
        self,
        preprocessor: Preprocessor,
        *,
        mesh=None,
        mesh_levels=(4, 3, 2),
        mesh_rotation=(17, 23, 11),
        width=32,
        refiners=(6, 6, 4),
        kernel_widths=None,
        latent_channels=4,
        activation=nn.SiLU,
        film_static_hidden=(32,),
        film_month_hidden=(64,) * 7,
        film_co2_hidden=(64, 64),
    ):
        super().__init__()
        if getattr(preprocessor, "statics", None) is None:
            raise ValueError("Fit the preprocessor with phi_s and lsm in train_ds or statics=ds")
        levels, rotation = tuple(mesh_levels), tuple(mesh_rotation)
        n = len(levels)
        if kernel_widths is None:
            kernel_widths = (width,) * n
        if not n or len(refiners) != n or len(kernel_widths) != n:
            raise ValueError("Supply one refiner count and one kernel width per mesh level")
        if any(type(v) is not int or v < 0 for v in (*levels, *refiners)):
            raise ValueError("Mesh levels and refiner counts must be nonnegative integers")
        widths = (width, latent_channels, *kernel_widths, *film_static_hidden,
                  *film_month_hidden, *film_co2_hidden)
        if any(type(v) is not int or v < 1 for v in widths):
            raise ValueError("All widths must be positive integers")
        if isinstance(activation, str):
            activation = ACTIVATIONS.get(activation.lower())
        if activation not in ACTIVATIONS.values():
            raise ValueError(f"Choose an activation from {tuple(ACTIVATIONS)}")

        self.preprocessor = preprocessor
        self.channels = len(preprocessor.variables)
        self.latent_channels = latent_channels
        self.mesh = _mesh(preprocessor, levels, rotation, mesh)
        self.latent_nodes = self.mesh.meshes[-1].n_nodes
        self.register_buffer("grid_xyz", self.mesh.grid.xyz.clone(), persistent=False)
        self.config = dict(
            mesh_levels=list(levels), mesh_rotation=list(rotation),
            width=width, latent_channels=latent_channels,
            refiners=list(refiners), kernel_widths=list(kernel_widths),
            activation=activation.__name__.lower(),
            film_static_hidden=list(film_static_hidden),
            film_month_hidden=list(film_month_hidden),
            film_co2_hidden=list(film_co2_hidden),
        )

        # Index 0 is the physical grid. The remaining entries run fine to coarse.
        self.film = nn.ModuleList(
            FiLM(width, film_static_hidden, film_month_hidden, film_co2_hidden, activation)
            for _ in range(n + 1)
        )
        self.neighbors = nn.ModuleList(Neighborhood(m) for m in self.mesh.neighbor_maps)

        self.position = _mlp(3, [width], width, activation)
        self.input_projection = nn.Linear(self.channels, width)
        self.mean = nn.Linear(width, latent_channels)
        self.down = nn.ModuleList(
            MeshStage(self.mesh.down_maps[i], self.neighbors[i], width,
                      refiners[i], kernel_widths[i], activation, bucketed=(i == 0))
            for i in range(n)
        )
        self.log_variance = nn.Linear(width, latent_channels)
        nn.init.zeros_(self.log_variance.weight)
        nn.init.constant_(self.log_variance.bias, -4.0)

        self.expand = nn.Linear(latent_channels, width)
        self.output_projection = nn.Linear(width, self.channels)
        self.up = nn.ModuleList(
            MeshStage(self.mesh.up_maps[i], self.neighbors[i], width,
                      refiners[i], kernel_widths[i], activation)
            for i in reversed(range(n))
        )
        self.to(device=preprocessor.center.device, dtype=preprocessor.center.dtype)
        self._pool_statics()
        self.register_load_state_dict_post_hook(self._after_load)

    @classmethod
    def from_config(cls, config, *, preprocessor, mesh=None):
        """Pass an architecture YAML path or a Python mapping."""
        if isinstance(config, (str, Path)):
            config = yaml.load(Path(config).read_text(encoding="utf-8"), Loader=_ConfigLoader)
        if not isinstance(config, Mapping):
            raise ValueError("Expected an autoencoder config mapping or a YAML path")
        return cls(preprocessor, mesh=mesh, **config)

    @torch.no_grad()
    def _pool_statics(self):
        # Cache only fixed geography. The FiLM projections must retain gradients.
        fields = self.preprocessor.statics
        self.film[0].geography = fields
        for i, stage in enumerate(self.down):
            fields = stage.fixed.pool(fields)
            self.film[i + 1].geography = fields

    def _after_load(self, module, incompatible_keys):
        self._pool_statics()

    def _masks(self, mask, batch):
        if mask is None:
            return [None] * len(self.film)
        if mask.ndim != 2 or mask.shape[0] not in (1, batch) or mask.shape[1] != len(self.grid_xyz):
            raise ValueError("Expected mask [1 or batch, grid nodes]")
        masks = [mask.to(self.grid_xyz).expand(batch, -1)]
        for i, stage in enumerate(self.down):
            support = stage.fixed.pool(masks[-1][..., None])[..., 0]
            # Any wet grid point activates its first mesh node. At coarser
            # levels keep fractional wet support for weighting source messages.
            masks.append((support > 0).to(support) if i == 0 else support)
        return masks

    def _conditions(self, month, co2, batch):
        if month.shape != (batch, 2) or co2.shape != (batch, 1):
            raise ValueError("Use month [B, 2] = (sin, cos) and co2 [B, 1] = ln(ppm/280)")
        return month.to(self.grid_xyz), co2.to(self.grid_xyz)

    def encode(self, x: Tensor, month: Tensor, co2: Tensor, *, mask=None) -> tuple[Tensor, Tensor]:
        """Standardized [B, N, C] -> posterior mean and log variance [B, M, D]."""
        if x.ndim != 3 or x.shape[1:] != (len(self.grid_xyz), self.channels):
            raise ValueError(f"Expected x [batch, {len(self.grid_xyz)}, {self.channels}]")
        month, co2 = self._conditions(month, co2, len(x))
        if mask is None:
            mask = self.preprocessor.node_mask(x)
        masks = self._masks(mask, len(x))
        terms = [film.modulation(month, co2) for film in self.film]

        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        h = self.input_projection(x) + self.position(self.grid_xyz)[None]
        for i, stage in enumerate(self.down):
            conditioned = self.film[i](h, terms[i])
            h = stage.transfer(h, conditioned, masks[i], masks[i + 1])
            h = stage.refine(h, self.neighbors[i], masks[i + 1], self.film[i + 1], terms[i + 1])

        return self.mean(h), self.log_variance(h).clamp(-20, 10)

    def decode(self, z: Tensor, month: Tensor, co2: Tensor, *, mask=None) -> Tensor:
        """Latents [B, M, D] -> standardized [B, N, C] at the supplied conditions."""
        if z.ndim != 3 or z.shape[1:] != (self.latent_nodes, self.latent_channels):
            raise ValueError(f"Expected z [batch, {self.latent_nodes}, {self.latent_channels}]")
        month, co2 = self._conditions(month, co2, len(z))
        if mask is None:
            mask = self.preprocessor.node_mask()
        masks = self._masks(mask, len(z))

        h = self.expand(z)
        for step, stage in enumerate(self.up):
            i = len(self.up) - 1 - step
            film = self.film[i + 1]
            terms = film.modulation(month, co2)
            h = stage.refine(h, self.neighbors[i], masks[i + 1], film, terms)
            h = stage.transfer(h, film(h, terms), masks[i + 1], masks[i])
        return self.output_projection(h)

    def forward(self, x, month, co2, *, mask=None, sample=False):
        """Reconstruct with the posterior mean unless sample=True."""
        if mask is None:
            mask = self.preprocessor.node_mask(x)
        mu, log_var = self.encode(x, month, co2, mask=mask)
        z = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu) if sample else mu
        return self.decode(z, month, co2, mask=mask)

    def save(self, path):
        """The state includes the fitted preprocessor. Geometry is rebuilt on load."""
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, *, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint["state_dict"]
        pr = Preprocessor.from_state_dict(state, prefix="preprocessor.")
        model = cls.from_config(checkpoint["config"], preprocessor=pr)
        model.load_state_dict(state)
        return model.to(device).eval()
