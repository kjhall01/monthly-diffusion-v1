# Monthly Diffusion preprocessing

This standalone module fits one atmosphere or ocean preprocessor. It uses the variable order and nonlinear transforms from the [campaign training script](https://github.com/kjhall01/monthly-diffusion/blob/cleanup/derecho-campaign/scripts/train_autoencoders.py). Keep it separate from the existing package while developing the new API. Existing scripts import additional symbols from the old module.

## Try it

Use Python 3.10+ with PyTorch 2.x, NumPy, xarray and PyYAML. The demo generates its own ocean fields, computes losses and gradients, restores an embedded checkpoint and processes held-out months. It runs on CPU without climate data or model weights.

```sh
python -m pip install torch numpy xarray PyYAML pytest
python demo.py
python -m pytest -q
```

## Fit once per training split

Each component has its own file. The keys under `variables` define selection and channel order. Keep their order when exporting YAML with `yaml.safe_dump(config, sort_keys=False)`. Use fields in the same physical units as the campaign data. In particular, `mtpr` is in kg m⁻² s⁻¹, `sic` is a fraction, and `mld` and `d20` are in meters.

```python
from preprocessing import Preprocessor

atmos = Preprocessor.from_config(train_atmos, "configs/atmosphere/preprocessor.yaml")
ocean = Preprocessor.from_config(train_ocean, "configs/ocean/preprocessor.yaml")
```

For a small experiment you can provide the mapping directly.

```python
from preprocessing import Identity, InverseSoftplus, Logit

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

Each transformed variable gets a mean over training time and longitude for each latitude. The scale is one **unweighted** population standard deviation of the residuals over all valid cells and months, floored at 1e-6. Fitting uses float64. Tensors default to float32.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `x`, `z` | [B, N, C] | B samples, N grid points, C variables |
| `pr.center` | [1, N, C] | Zonal means repeated along longitude |
| `pr.std` | [1, 1, C] | Global residual scales |
| `pr.lat_weights` | [1, N, 1] | Cosine of latitude |
| `pr.valid_mask` | [1, N, C] | Finite at least once in training, by variable |
| `pr.node_mask(z)` | [B, N] or None | Sample-specific SST support for the ocean |
| `pr.node_mask()` | [1, N] or None | Fitted SST support for generation |

Node index is `ilat * nlon + ilon`. The tensors are dense and suitable for graph operators. The mesh owns the edge indices. For an ocean rollout with B samples, expand the fitted node mask with `pr.node_mask().expand(B, -1)` if required by the decoder.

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

## Using the existing campaign autoencoder

Its tensor interface expects [B, C, H, W]. These reshapes adapt the boundary while preserving autograd. Here `month` and `co2` are the existing conditioning tensors and the current ocean model has `mask_aware=True` with SST first.

```python
grid = z.transpose(1, 2).reshape(len(z), len(pr.variables), len(pr.lat), len(pr.lon))
grid_hat, mean, logvar = ae.sample_reconstruction(grid, month, co2)
z_hat = grid_hat.flatten(2).transpose(1, 2)
```

## Save and restore

```python
torch.save(pr.state_dict(), "preprocessor.pt")
state = torch.load("preprocessor.pt", map_location="cpu", weights_only=True)
pr = Preprocessor.from_state_dict(state)
```

For the new autoencoder design, assigning `self.preprocessor = pr` in the constructor registers the module. To recover it from a parent state dictionary before building the rest of the model, use the matching prefix.

```python
torch.save(ae.state_dict(), "autoencoder.pt")
state = torch.load("autoencoder.pt", map_location="cpu", weights_only=True)
pr = Preprocessor.from_state_dict(state, prefix="preprocessor.")
```

The state dictionary includes a PyTorch extra-state entry containing configuration, coordinates and variable attributes. Use `torch.save` on the complete state dictionary and preserve this entry when handling weights. The original training dataset and YAML are unnecessary for reloading. For custom transforms, implement `forward`, `inverse` and `get_config`, then register the class in `TRANSFORMS` before loading.

