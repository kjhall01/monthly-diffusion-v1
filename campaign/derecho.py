"""One Derecho GPU node for four fits or their climate experiments."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

import torch
import yaml

from campaign import experiments, run
from monthly_diffusion.training.cli import STAGES, digest, run_stage, source_info, stage_lock
from monthly_diffusion.training.config import load_config

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("/glade/work/khall/MDv1")
DATA = WORK / "monthly-diffusion-data/data"
OUTPUT = WORK / "monthly-diffusion-v1-verification"


def pilot_jobs(data_root, output_root):
    cases = [c for c in run.read_cases() if c.member == "r1i1p1f1" and c.seed == 20260716]
    if len(cases) != 4:
        raise ValueError("The pilot requires one fit per era")
    args = argparse.Namespace(case=[c.case_id for c in cases], config=run.TEMPLATE,
                              data_root=str(data_root), output_root=output_root, device="cuda")
    output, jobs = run.plan(args)
    jobs.sort(key=lambda job: job[0].train_start)
    return output, jobs


def show(output, jobs):
    print(f"One node, four GPUs, training only. Output in {output}")
    for slot, (case, cfg, _) in enumerate(jobs):
        print(f"GPU {slot}  {case.case_id:37} {case.train_start}-{case.train_end}")
    print("Member:", jobs[0][1]["data"])
    print("Forcing:", jobs[0][1]["co2"])


def pending(jobs):
    """Check existing products before spending any GPU time."""
    slots = []
    for slot, (case, cfg, directory) in enumerate(jobs):
        if (directory / "diffusion/selection.json").exists():
            run.selected(cfg, directory, training=True)
            print("Already complete:", case.case_id)
        else:
            slots.append(slot)
    return slots


def snapshot(output, jobs, slots, suite=None):
    """Keep worker code and resolved YAMLs stable while PBS queues the job."""
    if suite is None:
        run.prepare(output, jobs)
    attempt = output / "pilot" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    attempt.mkdir(parents=True)
    for source in (ROOT / "monthly_diffusion").rglob("*.py"):
        target = attempt / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    (attempt / "campaign").mkdir()
    for name in ("__init__.py", "run.py", "experiments.py", "derecho.py", "derecho.pbs", "manifest.csv"):
        shutil.copyfile(ROOT / "campaign" / name, attempt / "campaign" / name)
    cases = []
    for slot, (case, cfg, _) in enumerate(jobs):
        path = attempt / (case.case_id + ".yaml")
        if suite is None:
            shutil.copyfile(output / "plan" / path.name, path)
        else:
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        cases.append(dict(slot=slot, case=case.case_id, config_sha256=digest(path),
                          sources=source_info(cfg) if suite is None else None))
    spec = dict(output=str(output), prefix=sys.prefix, torch=str(torch.__version__),
                slots=slots, cases=cases, experiments=suite)
    (attempt / "pilot.json").write_text(json.dumps(spec, indent=2) + "\n")
    return attempt


def check_previous(job_id):
    """Reject a duplicate submission while a queued or running job still exists."""
    result = subprocess.run(["qstat", "-xf", job_id], capture_output=True, text=True)
    if result.returncode and "unknown job id" in result.stderr.lower():
        return
    if result.returncode:
        raise RuntimeError(f"Cannot check job {job_id}: {result.stderr.strip()}")
    if not re.search(r"job_state\s*=\s*[FX]\b", result.stdout):
        raise RuntimeError(f"Job {job_id} is still active. Check qstat -f {job_id}")


def submit(output, jobs, account, suite=None):
    if (not account or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", account)
            or account in {"PROJECT", "YOUR_PROJECT", "YOUR_GPU_PROJECT"}):
        raise ValueError("Supply your Derecho GPU project with --account PROJECT")
    with stage_lock(output):
        latest = output / "pilot" / "last-job.txt"
        if latest.exists():
            check_previous(latest.read_text().strip())
        slots = pending(jobs) if suite is None else experiments.pending(jobs, suite)
        if not slots:
            print("All requested work verified. No job submitted.")
            return
        if not torch.version.cuda:
            raise RuntimeError("Activate a CUDA build of PyTorch before submission")
        if not (Path(sys.prefix) / "conda-meta").is_dir():
            raise RuntimeError("Activate the training conda environment before submission")
        attempt = snapshot(output, jobs, slots, suite)
        print("Attempt:", attempt, flush=True)
        command = ["qsub", "-A", account, "-v", "MD_CONDA_PREFIX,MD_PILOT_DIR",
                   "-o", str(attempt / "pbs.log"), "campaign/derecho.pbs"]
        env = dict(os.environ, MD_CONDA_PREFIX=sys.prefix, MD_PILOT_DIR=str(attempt))
        result = subprocess.run(command, cwd=attempt, env=env, stdout=subprocess.PIPE,
                                check=True, text=True)
        job_id = result.stdout.strip()
        latest.write_text(job_id + "\n")
        (attempt / "job-id.txt").write_text(job_id + "\n")
        print(f"Submitted one job {job_id}. Monitor with qstat -f {job_id}")


def device_tokens(visible):
    # Honor PBS ordering, including GPU UUIDs. Each worker uses its local cuda:0.
    tokens = [str(i) for i in range(4)] if visible is None else [s.strip() for s in visible.split(",")]
    if len(tokens) != 4 or len(set(tokens)) != 4 or not all(tokens):
        raise RuntimeError(f"Expected exactly four distinct visible GPUs, got {visible!r}")
    return tokens


def load_job(attempt, entry):
    path = attempt / (entry["case"] + ".yaml")
    if digest(path) != entry["config_sha256"]:
        raise ValueError(f"Changed training config {path}")
    cfg, directory, source = load_config(path)
    if cfg["device"] != "cuda" or (entry["sources"] is not None
                                    and source_info(cfg) != entry["sources"]):
        raise ValueError(f"Expected CUDA and unchanged inputs for {path}")
    return cfg, directory, source


def worker(attempt, entry, suite=None):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Worker needs exactly one visible GPU")
    torch.set_num_threads(4)
    torch.ones((32, 32), device="cuda").square().sum().item()
    print(f"{entry['case']} on {torch.cuda.get_device_name(0)} "
          f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}", flush=True)
    cfg, directory, source = load_job(attempt, entry)
    if suite is not None:
        return experiments.execute(entry["case"], cfg, directory, suite)
    for stage in STAGES:
        run_stage(cfg, directory, source, stage)
        torch.cuda.empty_cache()
    run.selected(cfg, directory, training=True)
    print(f"Verified all three stages of {entry['case']}", flush=True)


def supervise(attempt, entries, tokens):
    """Fail promptly on a bad worker. Workers checkpoint each epoch or forecast year."""
    active = {}
    try:
        for entry in entries:
            slot = entry["slot"]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=tokens[slot])
            log = attempt / f"gpu{slot}-{entry['case']}.log"
            print(f"GPU {tokens[slot]} -> {log}", flush=True)
            with log.open("w") as stream:
                proc = subprocess.Popen([sys.executable, "-u", "-m", "campaign.derecho",
                                         "_worker", "--slot", str(slot)], cwd=attempt,
                                        env=env, stdout=stream, stderr=subprocess.STDOUT)
            active[proc] = log
        while active:
            for proc, log in list(active.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                del active[proc]
                if rc != 0:
                    raise RuntimeError(f"Worker exited with {rc}. See {log}")
                print(f"Finished {log.name}", flush=True)
            if active:
                time.sleep(1)
    finally:
        for proc in active:
            proc.terminate()
        for proc in active:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


def execute(slot=None):
    if not os.environ.get("PBS_JOBID") or os.environ.get("PBS_ARRAY_INDEX") is not None:
        raise RuntimeError("Expected one standalone PBS allocation")
    spec = json.loads((ROOT / "pilot.json").read_text())
    if sys.prefix != spec["prefix"] or str(torch.__version__) != spec["torch"]:
        raise RuntimeError("The batch environment differs from submission")
    if slot is not None:
        if slot not in spec["slots"]:
            raise ValueError("Unexpected worker slot")
        return worker(ROOT, spec["cases"][slot], spec["experiments"])

    signal.signal(signal.SIGTERM, interrupted)
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, Python {sys.executable}", flush=True)
    if torch.cuda.device_count() != 4:
        raise RuntimeError("Derecho pilot requires four CUDA GPUs")
    tokens = device_tokens(os.environ.get("CUDA_VISIBLE_DEVICES"))
    entries = [spec["cases"][i] for i in spec["slots"]]
    # One parent holds the campaign lock. Children only take independent stage locks.
    with stage_lock(Path(spec["output"])):
        for entry in entries:
            load_job(ROOT, entry)
        if not shutil.which("nvidia-smi"):
            print("nvidia-smi unavailable. Continuing without utilization samples.", flush=True)
            supervise(ROOT, entries, tokens)
        else:
            monitor_workers(entries, tokens)
        if spec["experiments"] is not None:
            cases = {c.case_id: c for c in run.read_cases()}
            jobs = [(cases[e["case"]], *load_job(ROOT, e)[:2]) for e in spec["cases"]]
            if experiments.pending(jobs, spec["experiments"]):
                raise RuntimeError("Missing verified experiment outputs")
            print("All requested experiments verified.", flush=True)
            return
        for entry in spec["cases"]:
            cfg, directory, _ = load_job(ROOT, entry)
            run.selected(cfg, directory, training=True)
        print("All four campaign fits verified.", flush=True)


def monitor_workers(entries, tokens):
    with (ROOT / "gpu.csv").open("w") as log:
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total",
             "--format=csv", "--loop=30"], stdout=log)
        try:
            supervise(ROOT, entries, tokens)
        finally:
            monitor.terminate()
            monitor.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "check", "submit", "status", "_node", "_worker"),
                        metavar="{plan,check,submit,status}")
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--account", default=os.getenv("DERECHO_PROJECT"))
    parser.add_argument("--slot", type=int, choices=range(4), help=argparse.SUPPRESS)
    parser.add_argument("--experiments", action="store_true",
                        help="Evaluate the four completed fits instead of training")
    experiments.add_options(parser)
    args = parser.parse_args(argv)
    if not args.experiments and any(v is not None for v in
                                    (args.members, args.control_years, args.experiment, args.eval_data)):
        parser.error("rollout options require --experiments")
    if args.command == "_node":
        return execute()
    if args.command == "_worker":
        if args.slot is None:
            parser.error("missing worker slot")
        return execute(args.slot)
    output, jobs = pilot_jobs(args.data_root.expanduser().resolve(), args.output_root)
    if args.experiments:
        args.config = run.TEMPLATE
        design = experiments.design_from_args(args)
        experiments.show(jobs, design)
        if args.command == "plan":
            return
        spec = experiments.preflight(args, jobs, design, check_device=False)
        if args.command == "submit":
            return submit(output, jobs, args.account, spec)
        experiments.pending(jobs, spec)
        if args.command == "status" and (output / "pilot/last-job.txt").exists():
            print("Last submission: qstat -f", (output / "pilot/last-job.txt").read_text().strip())
        return
    show(output, jobs)
    if args.command == "plan":
        return
    if args.command == "status":
        latest = output / "pilot" / "last-job.txt"
        if latest.exists():
            print("Last submission: qstat -f", latest.read_text().strip())
        return run.status(jobs)
    run.check_inputs(jobs, check_device=False)
    if args.command == "submit":
        submit(output, jobs, args.account)


if __name__ == "__main__":
    main()
