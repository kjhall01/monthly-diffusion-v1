"""End-to-end CPU training on real NetCDF inputs with synthetic fields."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
import yaml

import monthly_diffusion as md
from examples.autoencoder import HERE, SMALL, example_data
from monthly_diffusion.training.cli import main
from monthly_diffusion.training.config import load_config
from monthly_diffusion.training.data import align_co2, month_ids, select_period, windows
from monthly_diffusion.training.diffusion import calibrate_tau
from monthly_diffusion.training.fit import fit


@pytest.fixture
def case(tmp_path):
    old_threads = torch.get_num_threads()
    cfg = yaml.safe_load((HERE / "configs/training.yaml").read_text())
    ds = example_data(nt=15)
    ds["t2m"] = 273 + ds.sst.fillna(10)
    ds.t2m.attrs["units"] = "K"
    ds.sst.attrs["units"] = "degC"
    ds.to_netcdf(tmp_path / "r2.nc")
    forcing = xr.Dataset({"co2": ("time", 350.0 + np.arange(15))},
                         coords={"time": ds.time + np.timedelta64(14, "D")})
    forcing.to_netcdf(tmp_path / "forcing.nc")
    cfg.update(epochs=2, device="cpu", threads=2, data_root=".", data="{member}.nc",
               co2="forcing.nc", output_root="runs", member="r2", batch_size=3,
               train_times=["2000-08", "2001-03"], valid_times=["2000-01", "2000-07"],
               autoencoder_config="ae.yaml", diffusion_config="diff.yaml",
               atmosphere_preprocessor="atmos.yaml",
               ocean_preprocessor=str(HERE / "configs/ocean/preprocessor.yaml"))
    cfg["diffusion"]["epochs"] = 1
    atmosphere = dict(variables={"t2m": {"transform": "identity"}})
    dit = dict(width=8, depth=1, n_heads=2, calendar_width=16, time_embedding_channels=8,
               atmosphere_tau=0.5, ocean_tau=3.0)
    for name, spec in (("case", cfg), ("ae", SMALL), ("diff", dit), ("atmos", atmosphere)):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    yield tmp_path / "case.yaml", ds
    torch.set_num_threads(old_threads)


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def test_all_stages_and_selection(case):
    path, ds = case
    args = ["all", "--config", str(path), "--seed", "4"]
    main(args)
    _, root, _ = load_config(path, seed=4)
    for stage in ("atmosphere", "ocean", "diffusion"):
        directory = root / stage
        summary = json.loads((directory / "selection.json").read_text())
        history = read_csv(directory / "history.csv")
        assert len(history) == (1 if stage == "diffusion" else 2)
        best = min(history, key=lambda r: float(r["valid_" + summary["validation_metric"]]))
        assert int(best["epoch"]) == summary["selected_epoch"]
        assert (directory / "training.yaml").read_text() == path.read_text()
        assert yaml.safe_load((directory / "resolved.yaml").read_text())["seed"] == 4
        assert "Selected epoch" in (directory / "train.log").read_text()

    # Reproduce the saved validation field metrics in one batch, including the short tail.
    ocean = root / "ocean"
    ae = md.Autoencoder.load(ocean / "model.pt")
    pr = ae.preprocessor
    cache = torch.load(ocean / "latents.pt", weights_only=True)
    valid = cache["valid"]
    assert valid["ppm"].tolist() == list(range(350, 357))
    assert cache["train"]["ppm"].tolist() == list(range(357, 365))
    raw = pr.to_graph(ds.isel(time=slice(7)))
    x = pr.scale(pr.apply_transforms(raw))
    month, co2 = valid["months"], (valid["ppm"][:, None] / 280).log()
    with torch.no_grad():
        mu, _ = ae.encode(x, month, co2)
        torch.testing.assert_close(mu, valid["mu"])
        pred = ae.decode(mu, month, co2, mask=pr.node_mask(x))
        nrmse = pr.weighted_mse(pred, x).sqrt()
        rmse = pr.weighted_mse(pr.invert_transforms(pr.invert_scale(pred)), raw).sqrt()
    epoch = json.loads((ocean / "selection.json").read_text())["selected_epoch"]
    rows = [r for r in read_csv(ocean / "fields.csv") if r["kind"] == "mean" and int(r["epoch"]) == epoch]
    assert [r["variable"] for r in rows] == list(pr.variables)
    assert rows[0]["units"] == "degC" and rows[0]["samples"] == "7"
    np.testing.assert_allclose([float(r["rmse"]) for r in rows], rmse, rtol=2e-5)
    np.testing.assert_allclose([float(r["nrmse"]) for r in rows], nrmse, rtol=2e-5)

    transition = md.CoupledLatentDiffusion.load(root / "diffusion/model.pt")
    torch.testing.assert_close(transition.ocean_mean, cache["train"]["mu"].mean((0, 1)))
    z = transition.normalize("ocean", valid["mu"])
    torch.testing.assert_close(transition.denormalize("ocean", z), valid["mu"])
    fields = read_csv(root / "diffusion/fields.csv")
    assert len(fields) == 3 * (1 + len(pr.variables))
    assert {row["lead_months"] for row in fields} == {"1", "2", "3"}
    assert {row["samples"] for row in fields} == {"3"}
    assert all(np.isfinite(float(row["rmse"])) for row in fields)
    score = read_csv(root / "diffusion/history.csv")[0]
    assert float(score["valid_transition"]) * 0.01 == pytest.approx(float(score["valid_loss"]))

    # Replay the three validation forecasts with the saved model. The validation
    # loader consumes a seed, and the v loss draws a random level at each lead.
    atmosphere = torch.load(root / "atmosphere/latents.pt", weights_only=True)["valid"]
    data = windows(transition.normalize("atmosphere", atmosphere["mu"]), z,
                   valid["months"], valid["ppm"], 3)
    torch.manual_seed(271828)
    a, o, m, ppm = next(iter(torch.utils.data.DataLoader(data, batch_size=3)))
    previous, current = (a[:, 0], o[:, 0]), (a[:, 1], o[:, 1])
    noise = (None, None)
    with torch.no_grad():
        for lead in (1, 2, 3):
            t = lead + 1
            cal = torch.cat((m[:, t-1], m[:, t-2], m[:, t]), dim=-1)
            h = [torch.cat(pair, dim=-1) for pair in zip(current, previous)]
            a, o, *noise = transition.sample(cal, *h, co2=ppm[:, t], previous_noise=noise)
            torch.randint(transition.diffusion_steps, (len(a),))
            previous, current = current, (a, o)
            pred = ae.decode(transition.denormalize("ocean", o), month[t:t+3], co2[t:t+3])
            expected = pr.weighted_mse(pred, x[t:t+3]).sqrt()
            actual = [float(r["nrmse"]) for r in fields if r["component"] == "ocean"
                      and int(r["lead_months"]) == lead]
            torch.testing.assert_close(torch.tensor(actual), expected)

    main(args)  # completed runs are reused
    assert len(read_csv(ocean / "history.csv")) == 2
    (ocean / "latents.pt").write_bytes(b"replaced cache")
    with pytest.raises(ValueError, match="Changed ocean artifact"):
        main(["diffusion", *args[1:]])


def test_cli_overrides_and_safety(case):
    path, _ = case
    with pytest.raises(ValueError, match="overlap"):
        load_config(path, train_times=["2000-07", "2000-10"])
    cfg, root, _ = load_config(path, member="r3")
    assert Path(cfg["data"]).name == "r3.nc" and "r3" in root.parts
    with pytest.raises(FileNotFoundError, match="No completed atmosphere"):
        main(["diffusion", "--config", str(path)])
    _, root, _ = load_config(path)
    main(["atmosphere", "--config", str(path), "--no-log-to-file"])
    assert not (root / "atmosphere/train.log").exists()
    path.write_text(path.read_text().replace("beta: 0.01", "beta: 0.03"))
    with pytest.raises(ValueError, match="Different settings"):
        main(["atmosphere", "--config", str(path)])


def test_monthly_coverage_and_forcing():
    time = xr.date_range("1999-12-01", periods=6, freq="MS", calendar="360_day", use_cftime=True)
    ds = xr.Dataset({"co2": ("time", np.arange(6) + 370)}, coords={"time": time})
    bounds = ["1999-12", "2000-05"]
    assert np.diff(month_ids(select_period(ds, bounds).time)).tolist() == [1] * 5
    with pytest.raises(ValueError, match="chronological"):
        select_period(ds.isel(time=[0, 1, 3, 4, 5]), bounds)
    with pytest.raises(ValueError, match="positive CO2"):
        align_co2(ds.isel(time=slice(1, None)), ds.time)
    with pytest.raises(ValueError, match="Duplicate months"):
        align_co2(ds.isel(time=[0, 0, 1]), ds.time)
    ds.co2.attrs["units"] = "mol/mol"
    with pytest.raises(ValueError, match="ppm"):
        align_co2(ds, ds.time)


def test_calibration_removes_season_and_linear_trend():
    t = torch.arange(96)
    z = torch.sin(t * 2 * torch.pi / 25).view(-1, 1, 1)
    noisy = z + (4 * (t % 12) + 3 * t).view(-1, 1, 1)
    assert calibrate_tau(z, t) == pytest.approx(calibrate_tau(noisy, t), rel=1e-4)
    with pytest.raises(ValueError, match="13 training months"):
        calibrate_tau(z[:12], t[:12])


def test_patience_keeps_actual_minimum_and_restores_online_weights(tmp_path):
    class Scalar(torch.nn.Linear):
        def save(self, path):
            torch.save(self.weight.detach(), path)

    model = Scalar(1, 1, bias=False)
    dataset = torch.utils.data.TensorDataset(torch.ones(1, 1))
    scores = iter([1.0, 0.999, 1.1, 1.2])
    validation_weights = []

    def step(model, batch, stats):
        if model.training:
            return {"loss": model(batch[0]).mean()}
        validation_weights.append(model.weight.detach().clone())
        return {"loss": torch.tensor(next(scores))}

    opt = dict(epochs=4, patience=2, batch_size=1, min_delta=0.01, weight_decay=0,
               learning_rate=0.01, eps=1e-6, ema_decay=0.995, validation_seeds=[1])
    result = fit(model, dict(train=dataset, valid=dataset), step, selection="loss",
                 cfg=dict(seed=0, device="cpu"), opt=opt, directory=tmp_path)
    assert result["selected_epoch"] == 2 and result["epochs_completed"] == 3
    saved = torch.load(tmp_path / "model.pt", weights_only=True)
    torch.testing.assert_close(saved, validation_weights[1])
    assert not torch.equal(saved, validation_weights[-1])
    torch.testing.assert_close(saved, model.weight)


def test_interrupt_replays_only_incomplete_epoch(case, monkeypatch):
    from monthly_diffusion.training import fit as engine

    path, _ = case
    args = ["atmosphere", "--config", str(path)]
    _, root, _ = load_config(path)
    directory = root / "atmosphere"
    save = engine.save_progress

    def interrupt(*args, **kwargs):
        if kwargs["epoch"] == 2:
            raise KeyboardInterrupt
        save(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(engine, "save_progress", interrupt)
        with pytest.raises(KeyboardInterrupt):
            main(args)
    assert (directory / "latest.pt").exists()
    assert not (directory / "selection.json").exists()
    main(args)
    assert not (directory / "latest.pt").exists()
    main([*args, "--output-root", "control"])
    _, control, _ = load_config(path, output_root="control")
    resumed = read_csv(directory / "history.csv")
    reference = read_csv(control / "atmosphere/history.csv")
    assert len(resumed) == 2
    for rows in (resumed, reference):
        for row in rows:
            row.pop("seconds")
    assert resumed == reference
    assert read_csv(directory / "fields.csv") == read_csv(control / "atmosphere/fields.csv")
    assert "Continuing after epoch 1" in (directory / "train.log").read_text()


def test_archived_config_and_new_inputs(case):
    path, _ = case
    main(["atmosphere", "--config", str(path)])
    cfg, root, _ = load_config(path)
    archived = root / "atmosphere/resolved.yaml"
    assert load_config(archived)[0] == cfg
    Path(cfg["data"]).touch()
    with pytest.raises(ValueError, match="Different settings or inputs"):
        main(["atmosphere", "--config", str(archived)])


def test_diffusion_without_the_original_grids(case):
    path, _ = case
    cfg, root, _ = load_config(path)
    for stage in ("atmosphere", "ocean"):
        main([stage, "--config", str(path)])
    Path(cfg["data"]).unlink()
    Path(cfg["co2"]).unlink()
    spec = yaml.safe_load(path.read_text())
    spec["diffusion"]["decoded_validation"] = False
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    main(["diffusion", "--config", str(path)])
    assert (root / "diffusion/model.pt").exists()
    assert not (root / "diffusion/fields.csv").exists()
