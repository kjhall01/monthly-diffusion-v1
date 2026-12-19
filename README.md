# Monthly Diffusion

The atmosphere and ocean each use a conditional spherical variational autoencoder. The defaults follow the [Derecho campaign](https://github.com/kjhall01/monthly-diffusion/tree/cleanup/derecho-campaign). Each preprocessor owns its fitted statistics, variable order and static fields. The autoencoder maps standardized grid nodes to a Gaussian posterior on the coarsest mesh.

## Try it

Run these commands from the repository root in a Python 3.10+ environment. The example uses synthetic fields on a small mesh, runs a backward pass and verifies a checkpoint reload.

```sh
python -m pip install -e ".[test]"
python examples/autoencoder.py
python monthly-preprocessing/demo.py
python -m pytest -q
```

## Verification campaign

The [five-member climate pilot](campaign/EXPERIMENTS.md) runs two 500-year fixed-CO₂ controls and a historical/SSP3-7.0 ensemble after training. Preview one fit with `python -m campaign.experiments plan` or all four Derecho pilot fits with `python -m campaign.derecho plan --experiments`.

The [Derecho pilot](campaign/DERECHO.md) submits four genuine training cases on one GPU node. Run `python -m campaign.derecho plan` to preview their assignment.

The [serial Mac mini guide](campaign/README.md) covers all 40 fits, held-out forecasts and restarts. Run `python campaign/run.py plan` to inspect the exact cases before launching anything.

## Train one case

Install with `python -m pip install -e .` from the repository root. Edit [configs/training.yaml](configs/training.yaml) to set the data and output roots, member, training and validation months, and seed. Then run all three stages in order.

```sh
md-train all --config configs/training.yaml
```

The defaults use r1i1p1f1, January 1966 through December 2006 for training, and January 1958 through December 1965 for validation. Each interval includes both endpoints. Keep evaluation data separate. For a verification campaign, reuse the base YAML and change the case at the command line.

```sh
md-train all --config configs/training.yaml \
    --member r2i1p1f1 --seed 1 \
    --train-times 1900-01 1940-12 --valid-times 1941-01 1948-12 \
    --data-root /glade/work/khall/MDv1/monthly-diffusion-data/data \
    --output-root /glade/work/khall/MDv1/runs --device cuda
```

You can also launch each stage separately. The two autoencoders are independent. Diffusion requires both selected models and their latent caches.

```sh
python scripts/train_atmos_autoencoder.py --config configs/training.yaml
python scripts/train_ocean_autoencoder.py --config configs/training.yaml
python scripts/train_diffusion.py --config configs/training.yaml
```

For a sequence of saved YAMLs, `bash scripts/train_all.sh configs/case1.yaml configs/case2.yaml` runs each stage in a fresh process and stops on failure. With no arguments it runs `configs/training.yaml`. The corresponding individual CLI stages are `md-train atmosphere`, `md-train ocean` and `md-train diffusion`.

### Inputs and settings

- Relative paths resolve from the training YAML. The three NetCDF paths resolve from `data_root`. The `{member}` token expands to the full member ID. Use one member per file, with monthly fields on a common `time, lat, lon` grid. Calendar months must be unique, complete, ordered and disjoint between splits.
- Each [atmosphere](configs/atmosphere/preprocessor.yaml) or [ocean](configs/ocean/preprocessor.yaml) YAML lists the fields in channel order. The reader also accepts `ohc300_700` for `ohc700_minus_ohc300`. Supply `phi_s` and `lsm` in the member file or set `statics` to another file on that grid.
- Provide monthly `co2(time)` in ppm in the configured forcing file. Set `co2: null` if the member file contains it. Alignment uses year and month, so time stamps can fall on different days. There is no extrapolation.
- Architecture settings live in [autoencoder.yaml](configs/autoencoder.yaml) and [diffusion.yaml](configs/diffusion.yaml). Shared optimizer, epoch limit and stopping settings can be overridden under `autoencoder` or `diffusion` in the training YAML. Use `--no-log-to-file` to keep console and CSV output only.
- Both physical and standardized tensors stay on the CPU between batches. At 1° resolution the two float32 atmosphere arrays for 588 months together require about 4.5 GiB, plus preprocessing and model memory.

### Outputs and restarting

Each case has its own directory under `output_root/<member>/<train-range>_<valid-range>/seed-<seed>/`. Its `atmosphere`, `ocean` and `diffusion` subdirectories contain the following files.

| File | Contents |
| --- | --- |
| `training.yaml`, `resolved.yaml` | Original training config and a runnable snapshot with overrides, absolute paths and embedded architecture and preprocessing configs |
| `history.csv` | One row per epoch with train and validation objectives, elapsed seconds, best epoch and patience counter |
| `fields.csv` | Physical RMSE, NetCDF unit if provided, standardized NRMSE and sample count by variable, split, prediction type and lead |
| `model.pt`, `selection.json` | Selected weights, fitted statistics, selected epoch, validation score, stopping status and artifact checksums |
| `latents.pt` | Autoencoder stages only. Chronological posterior means, month IDs, month features and CO₂ in ppm for each split |
| `train.log` | Optional progress log |

Rerun the same command after interruption. Each stage saves an atomic `latest.pt` with the optimizer, online and averaged parameters, best weights, patience counter and history offsets after each epoch. Training restarts at the next uncommitted epoch. The temporary checkpoint is removed after success. Completed stages are reused after checking settings and SHA-256 hashes of the selected model and latent cache. Source file checks use paths, sizes and modification times. Use a fresh output root if you change an experiment in place. Keep the same code and software environment when resuming.

### What the scores mean

[The VAE step](monthly_diffusion/training/autoencoder.py) minimizes the equally weighted mean of the per-variable standardized MSEs plus `beta` times KL per latent coordinate. Training uses posterior draws. Validation uses a fixed random seed for the sampled objective and also reports deterministic posterior-mean reconstructions. Early stopping tracks the validation objective with exponentially averaged weights. The lowest score wins even when the improvement is smaller than `min_delta`.

For each variable, `rmse` compares inverse-transformed predictions with the original physical field. `nrmse` is the root-mean-square error in transformed, standardized space. Each sample uses cosine latitude weights and its finite targets within fitted support. The epoch metric takes the square root **after** averaging sample MSEs. For nonlinear transforms, dividing physical RMSE by a physical standard deviation gives a different quantity.

[The diffusion step](monthly_diffusion/training/diffusion.py) fits channel means and population standard deviations on training latents. By default it estimates separate atmosphere and ocean AR(1) timescales from the lag-one correlation after removing a monthly climatology and linear trend for calibration only. A positive finite timescale needs more than 13 training months and a correlation strictly between zero and one. You can set explicit timescales in months in `diffusion.yaml`, with zero for independent noise.

The [rollout loss](monthly_diffusion/losses.py) starts with two observed latent states and advances three months by default. Windows stay within one split. The coupled denoisers use generated histories at later leads. Selection uses the unscaled validation velocity MSE averaged over components, leads and validation seeds. The loss multiplier controls the gradient scale. With `decoded_validation: true`, the first fixed validation draw is decoded at each lead and scored against observed fields. This is a single stochastic forecast per window. Set it to false to run diffusion entirely from the latent caches and omit its `fields.csv`.

Load selected models from a completed case with the package API.

```python
from pathlib import Path
import monthly_diffusion as md

run = Path("runs/r1i1p1f1/1966-01-2006-12_1958-01-1965-12/seed-0")
atmosphere = md.Autoencoder.load(run / "atmosphere/model.pt")
ocean = md.Autoencoder.load(run / "ocean/model.pt")
transition = md.CoupledLatentDiffusion.load(run / "diffusion/model.pt")
```

Use `transition.normalize("ocean", mu)` before supplying posterior means to the diffusion model and `transition.denormalize("ocean", z)` before decoding. The same convention applies to `"atmosphere"`.

## Encode, sample and decode

Given a training dataset `train_ds` and a batch `batch_ds` on the same grid, fit once and prepare a standardized tensor. The atmosphere and ocean use the same architecture YAML.

```python
import torch
import monthly_diffusion as md

pr = md.Preprocessor.from_config(train_ds, "configs/atmosphere/preprocessor.yaml")
ae = md.Autoencoder.from_config("configs/autoencoder.yaml", preprocessor=pr)

raw = pr.to_graph(batch_ds)
x = pr.scale(pr.apply_transforms(raw))

# co2_ppm contains one concentration per sample, in the same order as x.
m = torch.as_tensor(batch_ds.time.dt.month.values, dtype=torch.float32)
phase = 2 * torch.pi * (m - 1) / 12
month = torch.stack((phase.sin(), phase.cos()), dim=-1)
co2 = torch.log(torch.as_tensor(co2_ppm, dtype=torch.float32).reshape(-1, 1) / 280)

mu, log_var = ae.encode(x, month, co2)
z = mu + torch.exp(0.5 * log_var) * torch.randn_like(log_var)
xhat = ae.decode(z, month, co2)

mse = pr.weighted_mse(xhat, x)
kl = 0.5 * (mu.square() + log_var.expm1() - log_var).mean()
loss = mse.mean() + 0.01 * kl
```

- `x` and `xhat` have shape `[batch, grid nodes, variables]`. With the supplied M4 → M3 → M2 hierarchy, `mu` and `log_var` have shape `[batch, 162, 4]`. For diffusion inputs, use `mu`.
- Both methods require month features `[batch, 2]` and log CO₂ ratios `[batch, 1]`. Decoding a predicted latent uses the target month's conditions. No prior call to `encode` is needed.
- `ae(x, month, co2)` reconstructs from the mean. Use `sample=True` for a reparameterized draw. The caller controls the KL weight.
- For the ocean, `encode` infers the mask from finite SST. `decode` defaults to the fitted SST mask. To match transient missingness, pass `mask=pr.node_mask(x)` to both methods. The combined forward pass does this automatically.
- To share geometry on the same grid, pass `mesh=ae.mesh` when constructing the second model. The grid order, mesh levels and rotation must match.

## Static fields

By default the preprocessor reads `phi_s` (surface geopotential) and `lsm` (land fraction) from the training dataset. You can supply a separate dataset via `Preprocessor.from_config(train_ds, config, statics=static_ds)`. Time-dependent storage is accepted if the values are constant. The preprocessor checks the grid and stores normalized geopotential and unscaled land fraction in `pr.statics` with shape `[1, grid nodes, 2]`. These fields stay outside the predicted channels.

The model pools geography once per resolution and shares FiLM networks between the encoder and decoder. Geography and month modulate layer-normalized features before activation. CO₂ adds a shift after activation. Learned ECC updates supplement fixed averaging on the way down and barycentric interpolation on the way up.

## Fit once per training split

Each component has its own file. The keys under `variables` define selection and channel order. Keep their order when exporting YAML with `yaml.safe_dump(config, sort_keys=False)`. Use fields in the same physical units as the campaign data. In particular, `mtpr` is in kg m⁻² s⁻¹, `sic` is a fraction, and `mld` and `d20` are in meters.

```python
from monthly_diffusion import Preprocessor

atmos = Preprocessor.from_config(train_atmos, "configs/atmosphere/preprocessor.yaml")
ocean = Preprocessor.from_config(train_ocean, "configs/ocean/preprocessor.yaml")
```

For a small experiment you can provide the mapping directly.

```python
from monthly_diffusion import Identity, InverseSoftplus, Logit

pr = Preprocessor(
    train_ocean,
    transforms={
        "sst": Identity(),
        "mld": InverseSoftplus(scale=5),
        "sic": Logit(eps=1e-4),
    },
    node_mask_variable="sst",
)
```

Each selected field has dimensions `time`, `lat` and `lon` in any order. Use one-dimensional latitude and longitude coordinates. Subset any additional dimensions first. The preprocessor checks coordinate values and ordering for each dataset. It never infers the data split.

## Prepare the training tensors

```python
from torch.utils.data import DataLoader, TensorDataset

pr = ocean
x = pr.to_graph(train_ocean)
z = pr.scale(pr.apply_transforms(x))
loader = DataLoader(TensorDataset(x, z), batch_size=4, shuffle=True)

x_val = pr.to_graph(val_ocean)
z_val = pr.scale(pr.apply_transforms(x_val))
```

Keep the preprocessor on CPU while packing large datasets. For limited RAM, slice time into blocks and prepare one block at a time with the same fitted instance. Move the preprocessor and each training batch to the same device before computing losses. If the preprocessor is an autoencoder submodule, moving the parent also moves the preprocessor buffers.

With `centering: zonal`, each transformed variable gets a mean over training time and longitude for each latitude. With `centering: gridpoint`, the mean is over training time at each point. The scale is one **unweighted** population standard deviation of the residuals over all valid cells and months, floored at 1e-6. Fitting uses float64. Tensors default to float32.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `x`, `z` | [B, N, C] | B samples, N grid points, C variables |
| `pr.center` | [1, N, C] | Zonal means repeated along longitude |
| `pr.std` | [1, 1, C] | Global residual scales |
| `pr.lat_weights` | [1, N, 1] | Cosine of latitude |
| `pr.valid_mask` | [1, N, C] | Finite at least once in training, by variable |
| `pr.node_mask(z)` | [B, N] or None | Sample-specific SST support for the ocean |
| `pr.node_mask()` | [1, N] or None | Fitted SST support for generation |

Node index is `ilat * nlon + ilon`. The tensors are dense and suitable for graph operators. The mesh owns the edge indices.

## Compute losses and reconstruct fields

Given a standardized prediction `z_hat` for a batch `(x, z)`, the following operations run entirely in PyTorch.

```python
import torch

mse = pr.weighted_mse(z_hat, z)
reconstruction_loss = mse.mean()
with torch.no_grad():
    x_hat = pr.invert_transforms(pr.invert_scale(z_hat))
    physical_rmse = pr.weighted_mse(x_hat, x).sqrt()
    scores = dict(zip(pr.variables, physical_rmse.tolist()))
```

The loss uses the intersection of finite targets and fitted per-variable support. Cosine weights are normalized separately for each sample and variable, then averaged over samples. A sample with zero valid area in any channel raises an error. Missing predictions on valid targets remain visible. Keep the target NaNs until the loss is computed. Only zero-fill at the model input.

Inversion restores the training mask by default. Use `invert_transforms(y, mask=False)` for the raw inverse without that mask. Physical metrics should use the original target. Clipping can change exact endpoints, e.g. sea ice at 0 or 1.

For predictions in chronological order, export to xarray once. Pass matching timestamps explicitly, especially for shuffled batches. Omitting `time` uses integer indices.

```python
output = pr.to_xarray(x_hat, time=batch_times)
```

## Save and restore

```python
ae.save("autoencoder.pt")
ae = md.Autoencoder.load("autoencoder.pt", device="cpu")
pr = ae.preprocessor
```

This checkpoint contains the architecture, weights, statics and fitted preprocessor. Loading reconstructs the graph from the saved coordinates and returns the model in evaluation mode. Use `ae.train()` to resume training. The optimizer belongs to the training script. The checkpoint format is specific to this package.

For a separate preprocessing checkpoint, use the PyTorch state dictionary.

```python
torch.save(pr.state_dict(), "preprocessor.pt")
state = torch.load("preprocessor.pt", map_location="cpu", weights_only=True)
pr = Preprocessor.from_state_dict(state)
```

Keep the extra-state entry containing the transform configuration, coordinates and variable attributes. For custom transforms, implement `forward`, `inverse` and `get_config`, then register the class in `TRANSFORMS` before loading.
