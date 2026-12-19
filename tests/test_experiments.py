"""Small CPU checks of the control and historical/SSP3-7.0 protocols."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
import yaml

from campaign import derecho, experiments as exp, run
from examples.autoencoder import SMALL, example_data
from monthly_diffusion import Autoencoder, CoupledLatentDiffusion, Preprocessor, rollout
from monthly_diffusion.training.cli import digest, stage_id
from monthly_diffusion.training.config import load_config


def forcing_data():
    dates = np.arange("1850-01", "2101-01", dtype="datetime64[M]")
    return xr.Dataset({"co2": ("time", 284 + np.arange(len(dates)) / 10)}, coords={"time": dates})


def test_pilot_and_full_design(tmp_path, capsys):
    pilot, full = exp.Design(), exp.Design(members=16)
    for name in ("piControl", "pdControl"):
        a, b = pilot.rows(name)[:5], pilot.rows(name)[5:]
        assert {r["member"] for r in a} == {"r6i1p1f1"}
        assert [r["member"] for r in b] == list(rollout.evaluation_members()[:5])
        assert [r["ensemble"] for r in a + b] == ["A"] * 5 + ["B"] * 5
        assert len({r["seed"] for r in a + b}) == 10
        assert b == pilot.rows(exp.TRANSIENT)
        assert a == full.rows(name)[:5]
        assert b == full.rows(name)[16:21]
        assert len({r["seed"] for r in full.rows(name)}) == 32
        assert full.archive(tmp_path, name) != pilot.archive(tmp_path, name)
    for kwargs in [dict(members=0), dict(members=17), dict(control_years=0),
                   dict(names=("pdControl", "pdControl"))]:
        with pytest.raises(ValueError):
            exp.Design(**kwargs)
    exp.main(["plan", "--output-root", str(tmp_path)])
    assert "1 selected fit, 25 trajectories" in capsys.readouterr().out
    derecho.main(["plan", "--experiments", "--output-root", str(tmp_path)])
    assert "4 selected fits, 100 trajectories" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        derecho.main(["submit", "--members", "5"])
    assert not list(tmp_path.iterdir())


def test_control_calendars_and_forcing():
    source = forcing_data()
    design = exp.Design()
    for name, year in (("piControl", 1850), ("pdControl", 2014)):
        one_year = source.sel(time=str(year))
        dates, month, ppm = design.schedule(name, one_year)
        assert len(dates) == len(month) == len(ppm) == 6002
        assert dates[:3] == [f"{year}-01", f"{year}-02", f"{year}-03"]
        assert dates[-1] == f"{year+500}-02"
        torch.testing.assert_close(month[12:], month[:-12], rtol=0, atol=0)
        assert ppm[2:].unique().tolist() == pytest.approx([float(one_year.co2.mean())])
        np.testing.assert_allclose(ppm[:2], one_year.co2.values[:2])
        with pytest.raises(ValueError, match="positive CO2"):
            design.schedule(name, one_year.isel(time=slice(11)))
    dates, _, ppm = design.schedule(exp.TRANSIENT, source)
    assert len(dates) - 2 == 3010 and dates[-1] == "2100-12"
    np.testing.assert_allclose(ppm, source.co2)
    assert exp.Design(names=("pdControl",)).forcing_periods() == {2014: "2014-12"}


@pytest.fixture
def selected_fit(tmp_path):
    """Build real, small random checkpoints with the training CLI's selection receipts."""
    torch.manual_seed(8)
    case = next(c for c in run.read_cases() if c.case_id == exp.DEFAULT_CASE)
    cfg, _, _ = load_config(run.TEMPLATE)
    cfg.update(data_root=".", data="{member}.nc", co2="co2.nc", device="cpu",
               output_root="runs", autoencoder_config=SMALL, **case.settings())
    ds = example_data(nt=4).assign_coords(time=np.array(
        ["1850-01", "1850-02", "2014-01", "2014-02"], dtype="datetime64[M]"))
    ds["t2m"] = ds.sst.fillna(0)
    models = {}
    for component, var in (("atmosphere", "t2m"), ("ocean", "sst")):
        options = dict(variables={var: {"transform": "identity"}},
                       node_mask_variable=var if var == "sst" else None)
        cfg[component + "_preprocessor"] = options
        models[component] = Autoencoder.from_config(SMALL, preprocessor=Preprocessor.from_config(ds, options))
    for i, member in enumerate(exp.Design().heldout):
        (ds[["sst", "t2m"]] + i).assign_attrs(variant_label=member).to_netcdf(tmp_path / f"{member}.nc")
    forcing_data().to_netcdf(tmp_path / "co2.nc")
    template = tmp_path / "training.yaml"
    template.write_text(yaml.safe_dump(cfg, sort_keys=False))
    cfg, folder, _ = load_config(template, output_root=str(tmp_path / "runs/verification"))
    sources = {"co2": [Path(cfg["co2"]).stat().st_size, Path(cfg["co2"]).stat().st_mtime_ns]}
    models["diffusion"] = CoupledLatentDiffusion(
        n_latent_tokens=12, atmosphere_latent_channels=3, ocean_latent_channels=3,
        width=8, n_heads=2, depth=1, calendar_width=16, time_embedding_channels=8)
    hashes = {}
    for name, model in models.items():
        directory = folder / name
        directory.mkdir(parents=True)
        model.save(directory / "model.pt")
        inputs = dict(sources=sources, **(hashes if name == "diffusion" else {}))
        hashes[name] = {"model.pt": digest(directory / "model.pt")}
        receipt = dict(stage_id=stage_id(cfg, name), sha256=hashes[name], inputs=inputs)
        (directory / "selection.json").write_text(json.dumps(receipt))
    return template, folder


def test_experiment_cli_and_archive(selected_fit, monkeypatch):
    template, folder = selected_fit
    args = ["--config", str(template), "--control-years", "1"]
    design = exp.Design(control_years=1)
    exp.main(["check", *args])
    assert not (folder / "experiments").exists()
    # Keep the real sampler, encoders, noise, decoder and CLI. Shorten only the transient.
    schedule = exp.Design.schedule

    def short_schedule(self, name, co2):
        dates, calendar, ppm = schedule(self, name, co2)
        return dates[:14], calendar[:14], ppm[:14]

    monkeypatch.setattr(exp.Design, "schedule", short_schedule)
    exp.main(["run", *args])
    results = {}
    for name in design.names:
        path = design.archive(folder, name)
        identity = json.loads((path / "index.json").read_text())["identity"]
        assert identity["trajectories"] == design.rows(name)
        assert identity["experiment"] == name
        assert json.loads((path / "verified.json").read_text())["predicted_months"] == 12
        initial = torch.load(path / "initial.pt", weights_only=True)
        chunk = torch.load(path / "chunk-00000.pt", weights_only=True)
        results[name] = initial, chunk
        if name == exp.TRANSIENT:
            assert len(chunk["ppm"].unique()) == 12
            continue
        assert chunk["ppm"].unique().tolist() == [identity["fixed_co2_ppm"]]
        for component in rollout.COMPONENTS:
            x = initial[component]
            assert x.shape == (2, 10, 12, 3)
            assert torch.equal(x[:, :5], x[:, :1].expand_as(x[:, :5]))
            assert not torch.equal(x[:, 5], x[:, 6])
            assert not torch.equal(chunk[component][:, 0], chunk[component][:, 1])
    pi, transient = results["piControl"], results[exp.TRANSIENT]
    for c in rollout.COMPONENTS:
        assert torch.equal(pi[0][c][:, 5:], transient[0][c])
        assert torch.equal(pi[1]["noise"][c][5:], transient[1]["noise"][c])
    monkeypatch.setattr(rollout, "load_models", lambda *a: pytest.fail("repeated completed work"))
    exp.main(["run", *args])
    (design.archive(folder, "piControl") / "chunk-00000.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed archive"):
        exp.main(["check", *args])
