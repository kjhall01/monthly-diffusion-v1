from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
import yaml
from torch import nn

from demo import CONFIG, example_ocean
from monthly_diffusion import Identity, InverseSoftplus, Log1p, Logit, Preprocessor


@pytest.fixture
def ocean():
    ds = example_ocean()
    return ds, Preprocessor.from_config(ds, CONFIG)


def test_layout_and_xarray_round_trip(ocean):
    ds, pr = ocean
    assert pr.variables == ("sst", "ssh", "sss", "mld", "sic", "d20",
                            "ohc300", "ohc700_minus_ohc300")
    x = pr.to_graph(ds.transpose("lon", "time", "lat"))
    assert x.shape == (9, 12, 8)
    np.testing.assert_allclose(x[0, :, 0], ds.sst[0].values.ravel(), equal_nan=True)
    xr.testing.assert_identical(pr.to_xarray(x, time=ds.time), ds)
    assert pr.valid_mask.shape == pr.center.shape == (1, 12, 8)
    assert pr.std.shape == (1, 1, 8)
    assert pr.lat_weights.shape == (1, 12, 1)
    assert not list(pr.parameters())


def test_manual_constructor_and_training_only_statistics():
    ds = example_ocean()
    train = ds.isel(time=slice(0, 6))
    pr = Preprocessor(train, {"mld": InverseSoftplus(scale=5), "sst": Identity()})
    assert pr.node_mask() is None
    raw = train.mld.astype("float64") / 5
    y = raw + np.log(-np.expm1(-raw))
    mu = y.mean(("time", "lon"))
    sigma = float((y - mu).std(ddof=0))
    np.testing.assert_allclose(pr.center[0, :, 0], mu.values.repeat(4), rtol=1e-6)
    assert pr.std[0, 0, 0].item() == pytest.approx(sigma)
    # An extreme holdout must use the original statistics.
    val = ds.isel(time=slice(6, None)).copy(deep=True)
    val["mld"][:] = 500
    z = pr.scale(pr.apply_transforms(pr.to_graph(val)))
    expected = (100 - mu.values.repeat(4)) / sigma
    np.testing.assert_allclose(z[0, :, 0], expected, rtol=1e-6)


def test_masks_and_cosine_weighting(ocean):
    ds, pr = ocean
    x = pr.to_graph(ds)
    assert pr.node_mask().shape == (1, 12)
    assert pr.node_mask(x)[2, 5] and torch.isnan(x[2, 5, 3])
    assert not pr.valid_mask[0, 0].any()
    assert pr.valid_mask[0, 5, 3]  # only one month is missing
    pred = x.nan_to_num().clone()
    pred[:, :, :2] += torch.arange(12)[None, :, None]
    pred[2, 5, 3] = 1e6
    pred.requires_grad_()
    mse = pr.weighted_mse(pred, x)
    weights = np.cos(np.deg2rad(ds.lat.values)).repeat(4)[2:]
    expected = np.average(np.arange(2, 12)**2, weights=weights)
    np.testing.assert_allclose(mse[:2].detach(), expected, rtol=1e-6)
    assert mse[3] == 0
    mse.mean().backward()
    assert torch.isfinite(pred.grad).all()
    assert (pred.grad[~torch.isfinite(x)] == 0).all()


def test_loss_normalizes_each_sample_and_channel_separately(ocean):
    ds, pr = ocean
    y = pr.to_graph(ds)[:2]
    y[0, 3:, 0] = torch.nan
    pred = y.clone()
    pred[0, :, 0] += 1
    pred[1, :, 0] += 3
    assert pr.weighted_mse(pred, y)[0].item() == pytest.approx(5)
    pred[1, 3, 0] = torch.nan
    assert torch.isnan(pr.weighted_mse(pred, y)[0])
    y[0, :, 0] = torch.nan
    with pytest.raises(ValueError, match="valid area"):
        pr.weighted_mse(pred, y)


def test_sea_ice_endpoints_and_missing_support(ocean):
    ds, pr = ocean
    x = pr.to_graph(ds)
    z = pr.scale(pr.apply_transforms(x))
    assert torch.isfinite(z[torch.isfinite(x)]).all()
    decoded = pr.invert_transforms(pr.invert_scale(z.nan_to_num()))
    assert torch.isnan(decoded[:, :2]).all()
    assert decoded[0, 6, 4].item() == pytest.approx(1e-4, abs=1e-7)
    assert decoded[0, 9, 4].item() == pytest.approx(1-1e-4, abs=1e-7)
    assert pr.weighted_mse(decoded, x)[4] > 0


@pytest.mark.parametrize("transform", [Identity(), InverseSoftplus(5), Log1p(2), Logit()])
def test_transform_inverse_and_gradients(transform):
    x = torch.tensor([0.02, 0.35, 0.95], requires_grad=True)
    decoded = transform.inverse(transform(x))
    torch.testing.assert_close(decoded, x)
    decoded.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_standalone_and_parent_checkpoint(ocean, tmp_path):
    ds, pr = ocean
    pr.attrs["sst"]["valid_range"] = [-5.0, 55.0]
    initial = pr.to_graph(ds)
    parent = nn.Module()
    parent.preprocessor = pr
    parent.model = nn.Linear(8, 8)
    path = tmp_path / "model.pt"
    torch.save(parent.state_dict(), path)
    state = torch.load(path, weights_only=True, map_location="cpu")
    loaded = Preprocessor.from_state_dict(state, prefix="preprocessor.")
    standalone = Preprocessor.from_state_dict(pr.state_dict())
    for obj in (loaded, standalone):
        assert obj.variables == pr.variables
        assert obj.get_config() == pr.get_config()
        assert obj.attrs == pr.attrs
        assert obj.to_xarray(initial).sst.attrs["units"] == "degrees C"
        for name, tensor in pr.named_buffers():
            torch.testing.assert_close(tensor, obj.get_buffer(name))
        expected = pr.scale(pr.apply_transforms(initial))
        result = obj.scale(obj.apply_transforms(obj.to_graph(ds)))
        torch.testing.assert_close(result, expected, equal_nan=True)
    parent.preprocessor = loaded
    parent.load_state_dict(state, strict=True)


def test_atmospheric_config_and_round_trip():
    path = Path(__file__).resolve().parents[1] / "configs" / "atmosphere" / "preprocessor.yaml"
    cfg = yaml.safe_load(path.read_text())
    ds = example_ocean()
    atm = xr.Dataset({v: ds.mld for v in cfg["variables"]})
    pr = Preprocessor.from_config(atm, cfg)
    assert len(pr.variables) == 16
    assert pr.transforms["mtpr"].scale == 1e-5
    assert pr.node_mask() is None
    x = pr.to_graph(atm)
    z = pr.scale(pr.apply_transforms(x))
    restored = pr.invert_transforms(pr.invert_scale(z))
    torch.testing.assert_close(restored, x, equal_nan=True)


def test_bad_grid_and_bad_config(ocean):
    ds, pr = ocean
    with pytest.raises(ValueError, match="grid"):
        pr.to_graph(ds.isel(lat=slice(None, None, -1)))
    with pytest.raises(ValueError, match="Unknown transform"):
        Preprocessor(ds, {"sst": "misspelled"})
    with pytest.raises(ValueError, match="time coordinate"):
        pr.to_xarray(pr.to_graph(ds), time=[0])
    with pytest.raises(ValueError, match="No finite"):
        Preprocessor(ds.where(False), {"sst": Identity()})


def test_constant_cells_and_all_missing_latitude():
    ds = example_ocean()
    ds["sst"][:] = 2
    ds["sst"][:, 0, :] = np.nan
    ds["sst"].attrs["scale"] = np.float32(1)
    pr = Preprocessor(ds, {"sst": "identity"})
    assert pr.std.item() == pytest.approx(1e-6)
    assert (pr.center[0, :4] == 0).all()
    assert pr.valid_mask.sum() == 8
    assert type(pr.get_extra_state()["attrs"]["sst"]["scale"]) is float


def test_duplicate_yaml_variable_rejected(tmp_path):
    path = tmp_path / "preprocessor.yaml"
    path.write_text("variables:\n  sst: identity\n  sst: logit\n")
    with pytest.raises(ValueError, match="Duplicate YAML"):
        Preprocessor.from_config(example_ocean(), path)


def test_grid_adapter_and_channel_order_guard(ocean):
    ds, pr = ocean
    x = pr.to_graph(ds)
    grid = x.transpose(1, 2).reshape(len(x), len(pr.variables), len(pr.lat), len(pr.lon))
    torch.testing.assert_close(grid.flatten(2).transpose(1, 2), x, equal_nan=True)
    cfg = pr.get_config()
    cfg["variables"] = dict(reversed(list(cfg["variables"].items())))
    other = Preprocessor.from_config(ds, cfg)
    with pytest.raises(ValueError, match="channel order"):
        other.load_state_dict(pr.state_dict())


def test_new_holdout_cells_do_not_change_training_support(ocean):
    ds, pr = ocean
    x = pr.to_graph(ds).nan_to_num()
    pred = x.clone()
    pred[:, :2, :] += 1000  # previously missing at all times in training
    assert torch.all(pr.weighted_mse(pred, x) == 0)
