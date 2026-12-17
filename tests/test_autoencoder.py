"""Exercise the public interface using a small spherical mesh on CPU."""

import numpy as np
import pytest
import torch
import yaml

import monthly_diffusion as md
from examples.autoencoder import HERE, SMALL, conditions, example_data

OCEAN = HERE / "configs/ocean/preprocessor.yaml"


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    count = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(count)


@pytest.fixture
def batch():
    ds = example_data(nt=3)
    pr = md.Preprocessor.from_config(ds, OCEAN)
    x = pr.scale(pr.apply_transforms(pr.to_graph(ds)))
    month, co2 = conditions([1, 2, 3], [345, 346, 347])
    return pr, x, month, co2


def test_statics_stored_in_preprocessor(batch):
    pr, x, _, _ = batch
    ds = example_data(nt=3)
    assert pr.statics.shape == (1, x.size(1), 2)
    assert "statics" in dict(pr.named_buffers())
    topo = ds.phi_s.values
    np.testing.assert_allclose(pr.statics[0, :, 0], ((topo - topo.mean()) / topo.std()).ravel(),
                               rtol=1e-6)
    np.testing.assert_array_equal(pr.statics[0, :, 1], ds.lsm.values.ravel())
    assert "phi_s" not in pr.variables and "lsm" not in pr.variables
    separate = ds[["phi_s", "lsm"]].expand_dims(time=ds.time)
    other = md.Preprocessor.from_config(ds.drop_vars(["phi_s", "lsm"]), OCEAN, statics=separate)
    torch.testing.assert_close(other.statics, pr.statics)


def test_bad_statics():
    ds = example_data(nt=2)
    statics = ds[["phi_s", "lsm"]].expand_dims(time=ds.time).copy(deep=True)
    statics.phi_s[1, 1, 1] += 1
    with pytest.raises(ValueError, match="constant in time"):
        md.Preprocessor.from_config(ds, OCEAN, statics=statics)
    with pytest.raises(ValueError, match="grid"):
        md.Preprocessor.from_config(ds, OCEAN, statics=statics.isel(lon=slice(None, None, -1)))
    pr = md.Preprocessor.from_config(ds.drop_vars(["phi_s", "lsm"]), OCEAN)
    with pytest.raises(ValueError, match="phi_s"):
        md.Autoencoder.from_config(SMALL, preprocessor=pr)


def test_sampling_and_backprop(batch):
    pr, x, month, co2 = batch
    ae = md.Autoencoder.from_config(SMALL, preprocessor=pr)
    mu, log_var = ae.encode(x, month, co2)
    assert mu.shape == log_var.shape == (3, 12, 3)
    torch.testing.assert_close(log_var, torch.full_like(mu, -4))
    z = mu + torch.exp(0.5 * log_var) * torch.randn_like(log_var)
    xhat = ae.decode(z, month, co2)
    assert xhat.shape == x.shape and torch.isfinite(xhat).all()
    pr.weighted_mse(xhat, x).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ae.parameters())
    assert ae.log_variance.weight.grad.abs().sum() > 0
    assert ae.mean.weight.grad.abs().sum() > 0
    assert ae.preprocessor is pr
    torch.testing.assert_close(ae(x, month, co2), ae.decode(mu, month, co2))


def test_explicit_conditions_and_no_cached_batch(batch):
    pr, x, month, co2 = batch
    ae = md.Autoencoder.from_config(SMALL, preprocessor=pr)
    with pytest.raises(TypeError):
        ae.decode(torch.randn(3, 12, 3))
    with pytest.raises(ValueError, match="month"):
        ae.encode(x, month[:, 0], co2)
    with pytest.raises(ValueError, match="co2"):
        ae.encode(x, month, co2[:, 0])
    # FiLM outputs and transfer corrections start at zero. Perturb them
    # so the assertion checks that both conditioning paths actually work.
    with torch.no_grad():
        torch.manual_seed(20)
        for p in ae.parameters():
            p.add_(0.08 * torch.randn_like(p))
        z = torch.randn(3, 12, 3)
        before = ae.decode(z, month, co2)
        ae.encode(x[:1], month[:1], co2[:1])
        torch.testing.assert_close(ae.decode(z, month, co2), before)
        assert not torch.equal(ae.decode(z, -month, co2), before)
        assert not torch.equal(ae.decode(z, month, co2 + 1), before)


def test_per_sample_sst_mask(batch):
    pr, x, month, co2 = batch
    x[0, 0, 0] = torch.nan
    mask = pr.node_mask(x)
    assert pr.node_mask()[0, 0] and not mask[0, 0]
    ae = md.Autoencoder.from_config(SMALL, preprocessor=pr)
    mu, _ = ae.encode(x, month, co2)
    decoded = ae.decode(mu, month, co2, mask=mask)
    torch.testing.assert_close(decoded, ae(x, month, co2))
    torch.testing.assert_close(decoded[0, 0], ae.output_projection.bias)
    default = ae.decode(mu, month, co2)
    torch.testing.assert_close(default, ae.decode(mu, month, co2, mask=pr.node_mask()))


def test_atmosphere_and_shared_mesh(batch):
    pr, _, month, co2 = batch
    ocean = md.Autoencoder.from_config(SMALL, preprocessor=pr)
    ds = example_data(nt=3)
    ds["t2m"] = ds.sst.fillna(10.) + 273.15
    atm = md.Preprocessor(ds, {"t2m": md.Identity()}, centering="gridpoint")
    x = atm.scale(atm.apply_transforms(atm.to_graph(ds)))
    np.testing.assert_allclose(atm.center[0, :, 0], ds.t2m.mean("time").values.ravel(), rtol=1e-6)
    ae = md.Autoencoder.from_config(SMALL, preprocessor=atm, mesh=ocean.mesh)
    assert ae.mesh is ocean.mesh
    assert atm.node_mask() is None
    assert ae(x, month, co2).shape == (3, 288, 1)
    with pytest.raises(ValueError, match="Shared mesh"):
        md.Autoencoder.from_config(dict(SMALL, mesh_rotation=[0, 0, 0]),
                                   preprocessor=atm, mesh=ocean.mesh)


def test_save_load_without_dataset(batch, tmp_path):
    pr, x, month, co2 = batch
    file = tmp_path / "autoencoder.yaml"
    file.write_text(yaml.safe_dump(dict(SMALL, activation="gelu")))
    ae = md.Autoencoder.from_config(file, preprocessor=pr)
    with torch.no_grad():
        for p in ae.parameters():
            p.add_(0.01 * torch.randn_like(p))
        mu, _ = ae.encode(x, month, co2)
        reference = ae.decode(mu, month, co2)
    checkpoint = tmp_path / "ae.pt"
    ae.save(checkpoint)
    file.unlink()
    loaded = md.Autoencoder.load(checkpoint)
    assert loaded.config == ae.config and not loaded.training
    assert loaded.preprocessor.topo_mean == pr.topo_mean
    torch.testing.assert_close(loaded.preprocessor.statics, pr.statics)
    torch.testing.assert_close(loaded.decode(mu, month, co2), reference)
    torch.testing.assert_close(loaded.encode(x, month, co2)[0], mu)
    assert not any("geography" in k for k in loaded.state_dict())


def test_yaml_and_model_shapes(batch):
    pr, x, month, co2 = batch
    cfg = yaml.safe_load((HERE / "configs/autoencoder.yaml").read_text())
    assert cfg["mesh_levels"] == [4, 3, 2]
    with pytest.raises(ValueError, match="refiner count"):
        md.Autoencoder.from_config(dict(cfg, refiners=[1]), preprocessor=pr)
    with pytest.raises(ValueError, match="activation"):
        md.Autoencoder.from_config(dict(cfg, activation="unknown"), preprocessor=pr)
    ae = md.Autoencoder.from_config(SMALL, preprocessor=pr)
    with pytest.raises(ValueError, match="Expected x"):
        ae.encode(x[:, :-1], month, co2)
    with pytest.raises(ValueError, match="Expected z"):
        ae.decode(x, month, co2)
