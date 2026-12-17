"""Exact campaign coverage and small real-model verification forecasts."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
import yaml

from campaign import run
from examples.autoencoder import SMALL, example_data
from monthly_diffusion import Autoencoder, CoupledLatentDiffusion, Preprocessor, rollout
from monthly_diffusion.training.config import load_config


def test_plan_and_archived_settings(tmp_path, capsys):
    root = tmp_path / "output"
    args = ["--output-root", str(root), "--data-root", str(tmp_path), "--device", "cpu"]
    run.main(["plan", *args])
    output = capsys.readouterr().out
    assert "40 fits" in output and "2560 trajectories" in output
    assert not root.exists()
    run.main(["prepare", *args])
    files = list((root / "plan").glob("*.yaml"))
    assert len(files) == 40
    cases = run.read_cases()
    assert {c.member for c in cases} == {f"r{i}i1p1f1" for i in range(1, 6)}
    assert {c.seed for c in cases} == {20260716, 20260717}
    assert {(c.validation_start, c.validation_end, c.train_start, c.train_end,
             c.test_start, c.test_end) for c in cases} == {
        (1850, 1857, 1858, 1898, 1899, 1906), (1900, 1907, 1908, 1948, 1949, 1956),
        (1958, 1965, 1966, 2006, 2007, 2014), (2042, 2049, 2050, 2090, 2091, 2098)}
    paths = set()
    for case in cases:
        cfg, directory, _ = load_config(root / "plan" / (case.case_id + ".yaml"))
        assert all(cfg[key] == value for key, value in case.settings().items())
        assert not any("test" in k for k in cfg)
        assert case.member in Path(cfg["data"]).name
        assert cfg["epochs"] == 1000 and cfg["patience"] == 5
        assert cfg["autoencoder"]["beta"] == 0.01 and cfg["diffusion"]["rollout_steps"] == 3
        paths.add(directory)
    assert len(paths) == 40
    with pytest.raises(ValueError, match="Different settings"):
        run.main(["prepare", *args, "--data-root", str(tmp_path / "other")])
    with pytest.raises(ValueError, match="Unknown case"):
        run.main(["train", *args, "--case", "wrong"])


def test_rollout_pairing_and_calendar():
    rows = rollout.trajectories()
    assert len({r["seed"] for r in rows}) == len(rows) == 32
    assert {r["member"] for r in rows} == {f"r{i}i1p1f1" for i in range(6, 22)}
    assert {r["noise_base_seed"] for r in rows} == {20261123, 20261124}
    assert [r["seed"] for r in rows[:2]] == [1622650561, 3306242602]
    # Pair each (initial state, noise stream) across start years and fitted models.
    time = np.arange("1850-01", "2101-01", dtype="datetime64[M]")
    ds = xr.Dataset({"co2": ("time", 300 + np.arange(len(time)) / 10)}, coords={"time": time})
    for year, n in [(1850, 3010), (2050, 610)]:
        dates, months, ppm = rollout.forcing(ds, year)
        assert len(dates) == len(months) == len(ppm) == n + 2
        assert dates[2] == f"{year}-03" and dates[-1] == "2100-12"
        torch.testing.assert_close(months[0], torch.tensor([0., 1.]))
    grid = rollout.evaluation_timesteps()
    assert len(grid) == 31
    assert grid[::5] == (999, 674, 373, 120, 29, 6, 0)
    assert all(a > b for a, b in zip(grid, grid[1:]))


def test_input_check_and_serial_order(tmp_path, monkeypatch):
    c = run.read_cases()[0]
    cfg, _, _ = load_config(run.TEMPLATE)
    cfg.update(data_root=".", data="{member}.nc", co2="co2.nc", device="cpu",
               atmosphere_preprocessor={"variables": {"t2m": {"transform": "identity"}}})
    path = tmp_path / "example.yaml"
    path.write_text(yaml.safe_dump(cfg))
    times = np.arange("1850-01", "1899-01", dtype="datetime64[M]")
    ds = example_data(nt=len(times)).assign_coords(time=times)
    ds["t2m"] = ds.sst.fillna(0)
    ds.to_netcdf(tmp_path / f"{c.member}.nc")
    xr.Dataset({"co2": ("time", np.full(len(times), 300.))}, coords={"time": times}).to_netcdf(
        tmp_path / "co2.nc")
    output = tmp_path / "results"
    args = ["--config", str(path), "--case", c.case_id, "--output-root", str(output)]
    run.main(["check", *args])
    assert not output.exists()
    with pytest.raises(FileNotFoundError, match="r6i1p1f1"):
        run.main(["check-rollout", *args])
    calls = []

    def train_process(cmd, check):
        assert check
        calls.append(cmd[3])
        assert Path(cmd[-1]).name == c.case_id + ".yaml"
        if cmd[3] == "ocean":
            raise RuntimeError("failed")

    monkeypatch.setattr(run.subprocess, "run", train_process)
    with pytest.raises(RuntimeError, match="failed"):
        run.main(["train", *args])
    assert calls == ["atmosphere", "ocean"]


@pytest.fixture
def one_thread():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


def test_paired_rollout_restart_and_corruption(tmp_path, monkeypatch, one_thread):
    torch.manual_seed(6)
    ds = example_data(nt=16)
    ds["co2"] = ("time", 360 + np.arange(16))
    ds["t2m"] = ds.sst.fillna(0)
    paths = {"r6i1p1f1": tmp_path / "r6.nc", "r7i1p1f1": tmp_path / "r7.nc"}
    # Held-out files contain no future observations at all.
    for path in paths.values():
        ds.isel(time=slice(2)).drop_vars("co2").to_netcdf(path)
    aes = {}
    for name, var in (("atmosphere", "t2m"), ("ocean", "sst")):
        pr = Preprocessor(ds, {var: {"transform": "identity"}},
                          node_mask_variable=var if var == "sst" else None)
        aes[name] = Autoencoder.from_config(SMALL, preprocessor=pr).eval()
    model = CoupledLatentDiffusion(n_latent_tokens=12, atmosphere_latent_channels=3,
                                   ocean_latent_channels=3, width=8, n_heads=2,
                                   depth=1, calendar_width=16, time_embedding_channels=8,
                                   sampler_timesteps=rollout.evaluation_timesteps()).eval()
    schedule = rollout.forcing(ds, 2000, end="2001-04")
    args = (aes, model, paths, 2000, schedule, {"example": 1}, 2)
    reference, retry = tmp_path / "reference", tmp_path / "retry"
    rollout.run_start(reference, *args)
    record = rollout.record

    def stop(directory, index, name, payload):
        if name == "chunk-00001.pt":
            raise KeyboardInterrupt
        record(directory, index, name, payload)

    with monkeypatch.context() as patch:
        patch.setattr(rollout, "record", stop)
        with pytest.raises(KeyboardInterrupt):
            rollout.run_start(retry, *args)
    assert not (retry / "verified.json").exists()
    torch.manual_seed(999)
    rollout.run_start(retry, *args)
    assert json.loads((retry / "verified.json").read_text())["predicted_months"] == 14
    for name in ("initial.pt", "chunk-00000.pt", "chunk-00001.pt"):
        actual = torch.load(retry / name, weights_only=True)
        expected = torch.load(reference / name, weights_only=True)
        assert actual["dates"] == expected["dates"]
        for key in (*rollout.COMPONENTS, "ppm", "noise", "rng"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        assert actual["ocean"].shape[1:] == (4, 12, 3)
        same = torch.equal(actual["ocean"][:, 0], actual["ocean"][:, 1])
        assert same == (name == "initial.pt")
    assert actual["dates"] == ["2001-03", "2001-04"]
    rollout.run_start(retry, *args)
    (retry / "chunk-00000.pt").write_bytes(b"stale")
    with pytest.raises(ValueError, match="changed archive"):
        rollout.run_start(retry, *args)


def test_holdout_path_reuse_rejected(tmp_path):
    with pytest.raises(ValueError, match="also a training input"):
        run.main(["check-rollout", "--data-root", str(tmp_path), "--eval-data",
                  str(tmp_path / "e3smv2-five-member-1850-2100/regular_latlon_1deg"
                      / "e3smv2_monthly_1deg_r1i1p1f1_185001-210012.nc")])
