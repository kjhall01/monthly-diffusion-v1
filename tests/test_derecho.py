"""Offline checks for the single-node pilot. No scheduler or GPU required."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

from campaign import derecho as pilot


def test_exact_four_full_cases(tmp_path):
    output, jobs = pilot.pilot_jobs(tmp_path, tmp_path / "runs")
    assert [case.train_start for case, _, _ in jobs] == [1858, 1908, 1966, 2050]
    assert len({path for _, _, path in jobs}) == 4
    for case, cfg, path in jobs:
        assert cfg["seed"] == case.seed == 20260716
        assert cfg["member"] == "r1i1p1f1" and cfg["device"] == "cuda"
        assert cfg["epochs"] == 1000 and cfg["patience"] == 5
        assert cfg["autoencoder_config"]["mesh_levels"] == [4, 3, 2]
        assert cfg["diffusion"]["rollout_steps"] == 3
        assert path.is_relative_to(output)
    assert not output.exists()


@pytest.fixture
def queue(tmp_path, monkeypatch):
    output, jobs = pilot.pilot_jobs(tmp_path, tmp_path / "runs")
    for key in ("data", "co2"):
        p = Path(jobs[0][1][key])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"synthetic file identity")
    (tmp_path / "conda-meta").mkdir()
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(torch.version, "cuda", "12.4")
    return output, jobs


def test_one_submission_frozen_configs_and_duplicate_guard(queue, monkeypatch):
    output, jobs = queue
    calls = []

    def fake_pbs(cmd, **kw):
        calls.append(cmd)
        if cmd[0] == "qstat":
            return subprocess.CompletedProcess(cmd, 0, "  job_state = Q\n", "")
        assert cmd[0:3] == ["qsub", "-A", "TEST123"]
        assert "-J" not in cmd
        attempt = kw["cwd"]
        assert kw["env"]["MD_PILOT_DIR"] == str(attempt)
        assert kw["env"]["MD_CONDA_PREFIX"] == sys.prefix
        pbs = (attempt / cmd[-1]).read_text()
        assert "#PBS -l select=1:ncpus=64:ngpus=4:mem=400GB" in pbs
        assert "walltime=04:00:00" in pbs and "job_priority=economy" in pbs
        assert "module load conda cuda" in pbs and "#PBS -J" not in pbs
        assert (attempt / "monthly_diffusion/training/cli.py").is_file()
        return subprocess.CompletedProcess(cmd, 0, "1234.site\n", "")

    monkeypatch.setattr(pilot.subprocess, "run", fake_pbs)
    pilot.submit(output, jobs, "TEST123")
    assert (output / "pilot/last-job.txt").read_text().strip() == "1234.site"
    attempt = next(p.parent for p in (output / "pilot").glob("*/pilot.json"))
    spec = json.loads((attempt / "pilot.json").read_text())
    assert spec["slots"] == [0, 1, 2, 3]
    for entry, (case, cfg, directory) in zip(spec["cases"], jobs, strict=True):
        assert entry["case"] == case.case_id
        loaded, path, source = pilot.load_job(attempt, entry)
        assert loaded == cfg == yaml.safe_load(source)
        assert path == directory
    with pytest.raises(RuntimeError, match="still active"):
        pilot.submit(output, jobs, "TEST123")
    assert [args[0] for args in calls] == ["qsub", "qstat"]
    Path(jobs[0][1]["data"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="unchanged"):
        pilot.load_job(attempt, spec["cases"][0])


def test_no_paid_job_for_completed_or_missing_inputs(queue, monkeypatch):
    output, jobs = queue
    monkeypatch.setattr(pilot.run, "selected", lambda *a, **kw: {})
    for i, (_, _, directory) in enumerate(jobs):
        assert pilot.pending(jobs) == list(range(i, 4))
        (directory / "diffusion").mkdir(parents=True)
        (directory / "diffusion/selection.json").touch()

    def fail(*args, **kwargs):
        pytest.fail("unexpected scheduler call")

    monkeypatch.setattr(pilot.subprocess, "run", fail)
    pilot.submit(output, jobs, "TEST")
    assert not (output / "pilot").exists()
    with pytest.raises(FileNotFoundError, match="Missing campaign inputs"):
        pilot.main(["submit", "--data-root", str(output / "missing"), "--account", "TEST"])


def test_assignment_and_signal_cleanup(tmp_path, monkeypatch):
    assert pilot.device_tokens(None) == ["0", "1", "2", "3"]
    for invalid in ("", "0,0,1,2", "1,2,3", "0,1,2,3,4"):
        with pytest.raises(RuntimeError, match="distinct"):
            pilot.device_tokens(invalid)
    package = tmp_path / "campaign"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "derecho.py").write_text("""
import os, sys, time
from pathlib import Path
slot = sys.argv[-1]
print(os.environ["CUDA_VISIBLE_DEVICES"], os.getpid(), flush=True)
if os.environ.get("FAIL_WORKER"):
    if slot == "2":
        sys.exit(5)
    time.sleep(60)
""")
    tokens = pilot.device_tokens("GPU-2,GPU-0,GPU-3,GPU-1")
    entries = [dict(slot=i, case=str(i)) for i in range(4)]
    pilot.supervise(tmp_path, entries, tokens)
    for i, token in enumerate(tokens):
        assert (tmp_path / f"gpu{i}-{i}.log").read_text().split()[0] == token

    monkeypatch.setenv("FAIL_WORKER", "yes")
    with pytest.raises(RuntimeError, match="exited with 5"):
        pilot.supervise(tmp_path, entries, tokens)
    for path in tmp_path.glob("gpu*.log"):
        pid = int(path.read_text().split()[1])
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_no_cpu_fallback_or_array(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises(RuntimeError, match="exactly one"):
        pilot.worker(None, None)
    monkeypatch.setenv("PBS_JOBID", "123")
    monkeypatch.setenv("PBS_ARRAY_INDEX", "0")
    with pytest.raises(RuntimeError, match="standalone"):
        pilot.execute()


def test_snapshot_resolves_local_package_and_configs(queue):
    output, jobs = queue
    attempt = pilot.snapshot(output, jobs, [0, 1, 2, 3])
    subprocess.run(["bash", "-n", "campaign/derecho.pbs"], cwd=attempt, check=True)
    # Even a different checkout on PYTHONPATH must not shadow the submitted source.
    probe = """
from pathlib import Path
import json
from campaign import derecho
import monthly_diffusion
assert Path(monthly_diffusion.__file__).resolve().parent.parent == Path.cwd()
assert derecho.ROOT == Path.cwd()
spec = json.loads(Path("pilot.json").read_text())
for entry in spec["cases"]:
    cfg, _, _ = derecho.load_job(Path.cwd(), entry)
    assert cfg["device"] == "cuda"
"""
    subprocess.run([sys.executable, "-c", probe], check=True, cwd=attempt,
                   env=dict(os.environ, PYTHONPATH=str(pilot.ROOT)))


def test_rollout_submission_uses_frozen_design_and_never_trains(queue, monkeypatch):
    output, jobs = queue
    spec = dict(design=dict(members=5, control_years=500, names=["piControl"]), inputs={}, models={})
    monkeypatch.setattr(pilot.experiments, "pending", lambda *args: [1, 3])
    monkeypatch.setattr(pilot, "pending", lambda *a: pytest.fail("training path"))
    monkeypatch.setattr(pilot, "run_stage", lambda *a: pytest.fail("training path"))

    def fake_submit(cmd, **kwargs):
        assert cmd[0] == "qsub" and "-J" not in cmd
        return subprocess.CompletedProcess(cmd, 0, "456.site\n", "")

    monkeypatch.setattr(pilot.subprocess, "run", fake_submit)
    pilot.submit(output, jobs, "TEST", spec)
    attempt = next((output / "pilot").glob("*/pilot.json")).parent
    assert (attempt / "campaign/experiments.py").is_file()
    frozen = json.loads((attempt / "pilot.json").read_text())
    assert frozen["slots"] == [1, 3] and frozen["experiments"] == spec
    assert not (output / "plan").exists()
    monkeypatch.setattr(pilot, "ROOT", attempt)
    monkeypatch.setenv("PBS_JOBID", "456.site")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "test")
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(torch, "ones", lambda *a, **kw: torch.zeros(1))
    calls = []
    monkeypatch.setattr(pilot.experiments, "execute", lambda *args: calls.append(args))
    pilot.execute(slot=1)
    case, cfg, path = jobs[1]
    assert calls == [(case.case_id, cfg, path, spec)]
    with pytest.raises(ValueError, match="Unexpected worker"):
        pilot.execute(slot=0)
