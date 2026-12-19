"""Serial verification campaign. See campaign/README.md for the experiment design."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import xarray as xr
import yaml

from monthly_diffusion.preprocessing import _grid
from monthly_diffusion.training.cli import STAGES, completed, source_info, stage_lock
from monthly_diffusion.training.config import load_config
from monthly_diffusion.training.data import align_co2, select_period
from monthly_diffusion.rollout import evaluation_members, forecast, forcing, trajectories

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE.parent / "configs/training.yaml"
MANIFEST = HERE / "manifest.csv"
STARTS = (1850, 2050)
SEEDS = (20260716, 20260717)


@dataclass(frozen=True)
class Case:
    case_id: str
    era: str
    member: str
    seed: int
    validation_start: int
    validation_end: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int

    def settings(self):
        # The test period stays in manifest.csv and never becomes a trainer argument.
        return dict(member=self.member, seed=self.seed, epochs=1000,
                    train_times=[f"{self.train_start}-01", f"{self.train_end}-12"],
                    valid_times=[f"{self.validation_start}-01", f"{self.validation_end}-12"])


def read_cases(path=MANIFEST):
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        cases = [Case(**{k: v if k in ("case_id", "era", "member") else int(v)
                         for k, v in row.items()}) for row in rows]
    eras = {c.era for c in cases}
    expected = {(era, f"r{i}i1p1f1", seed) for era in eras for i in range(1, 6) for seed in SEEDS}
    if (len(eras) != 4 or len(cases) != 40 or len({c.case_id for c in cases}) != 40
            or {(c.era, c.member, c.seed) for c in cases} != expected):
        raise ValueError("Expected the 40 unique era/member/training-seed combinations")
    bounds = {}
    for c in cases:
        years = (c.validation_start, c.validation_end, c.train_start, c.train_end,
                 c.test_start, c.test_end)
        v = c.validation_start
        if (years != (v, v+7, v+8, v+48, v+49, v+56) or bounds.setdefault(c.era, years) != years
                or c.case_id != f"{c.era}_{c.member.split('i')[0]}_s{c.seed}"):
            raise ValueError(f"Invalid split or ID for {c.case_id}")
    if {years[0] for years in bounds.values()} != {1850, 1900, 1958, 2042}:
        raise ValueError("Check the four era boundaries against the original manifest")
    return cases


def plan(args):
    cases = read_cases()
    if args.case:
        unknown = set(args.case) - {c.case_id for c in cases}
        if unknown:
            raise ValueError(f"Unknown case IDs {sorted(unknown)}. See 'plan' for the list.")
        cases = [c for c in cases if c.case_id in args.case]
    base, _, _ = load_config(args.config, data_root=args.data_root, device=args.device)
    output = args.output_root or Path(base["output_root"]) / "verification"
    output = Path(output).expanduser().resolve()
    jobs = []
    for case in cases:
        cfg, directory, _ = load_config(args.config, **case.settings(), device=args.device,
                                         data_root=args.data_root, output_root=str(output))
        for key in ("autoencoder", "diffusion"):
            cfg[key].pop("epochs", None)  # the campaign uses one shared 1,000-epoch cap
        jobs.append((case, cfg, directory))
    return output, jobs


def show(jobs):
    print("Case                                  Validation  Training   Reserved test")
    for c, _, _ in jobs:
        print(f"{c.case_id:37} {c.validation_start}-{c.validation_end}   "
              f"{c.train_start}-{c.train_end}  {c.test_start}-{c.test_end}")
    print(f"{len(jobs)} fits, {3 * len(jobs)} training stages, one at a time.")
    print(f"Separate evaluation: {len(jobs) * len(STARTS) * len(trajectories())} trajectories.")
    print("Device:", jobs[0][1]["device"], "  Epoch cap:", jobs[0][1]["epochs"])
    print("First training file:", jobs[0][1]["data"])
    print("CO2:", jobs[0][1]["co2"])


def prepare(output, jobs):
    """Materialize runnable YAMLs. Refuse to mix different protocols in one root."""
    folder = output / "plan"
    folder.mkdir(parents=True, exist_ok=True)
    shared = {key: value for key, value in jobs[0][1].items()
              if key not in ("member", "data", "seed", "train_times", "valid_times")}
    files = {"manifest.csv": MANIFEST.read_text(),
             "shared.json": json.dumps(shared, indent=2) + "\n",
             "evaluation.json": json.dumps(dict(start_years=STARTS, last_month="2100-12",
                                                trajectories=trajectories()), indent=2) + "\n"}
    for case, cfg, _ in jobs:
        files[case.case_id + ".yaml"] = yaml.safe_dump(cfg, sort_keys=False)
    for name, text in files.items():
        path = folder / name
        if path.exists() and path.read_text() != text:
            raise ValueError(f"Different settings in {path}. Choose a new --output-root.")
    for name, text in files.items():
        path = folder / name
        if not path.exists():
            pending = path.with_suffix(".tmp")
            pending.write_text(text)
            pending.replace(path)


def check_fields(ds, cfg, member, grid):
    label = ds.attrs.get("variant_label")
    if label and label != member:
        raise ValueError(f"Requested {member} but found variant_label={label}")
    axes = _grid(ds)
    if grid is not None and any(not np.array_equal(x, y) for x, y in zip(grid, axes)):
        raise ValueError(f"Grid or coordinate order differs for {member}")
    for component in ("atmosphere", "ocean"):
        for name in cfg[component + "_preprocessor"]["variables"]:
            if name == "ohc700_minus_ohc300" and name not in ds:
                name = "ohc300_700"
            if name not in ds or set(ds[name].dims) != {"time", "lat", "lon"}:
                raise ValueError(f"{member} needs {name}(time, lat, lon)")
    return axes


def check_inputs(jobs, heldout=None, *, check_device=True, forcing_periods=None):
    """Check coordinates and metadata. A training-only queue needs only its own members."""
    first = jobs[0][1]
    if not first["co2"]:
        raise ValueError("Set co2 in the template to the shared monthly forcing file")
    paths = heldout or {c.member: Path(cfg["data"]) for c, cfg, _ in jobs}
    if len(set(paths.values())) != len(paths):
        raise ValueError("Each member needs a distinct NetCDF file")
    missing = [str(p) for p in [Path(first["co2"]), *paths.values()] if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing campaign inputs\n" + "\n".join(missing))
    device = first["device"]
    if check_device:
        torch.ones(1, device=device).cpu()
    grid = None
    with xr.open_dataset(first["co2"]) as co2:
        if heldout:
            forcing_periods = forcing_periods or {year: "2100-12" for year in STARTS}
            for year, end in forcing_periods.items():
                forcing(co2, year, end)
        for member, path in paths.items():
            with xr.open_dataset(path, cache=False) as ds:
                grid = check_fields(ds, first, member, grid)
                if heldout:
                    for year in forcing_periods:
                        select_period(ds, [f"{year}-01", f"{year}-02"])
                else:
                    if not first["statics"] and not {"phi_s", "lsm"} <= set(ds.variables):
                        raise ValueError(f"Missing phi_s or lsm in {path}")
                    periods = {tuple(cfg[key]) for case, cfg, _ in jobs if case.member == member
                               for key in ("train_times", "valid_times")}
                    for period in periods:
                        align_co2(co2, select_period(ds, period).time)
    if not heldout and first["statics"]:
        with xr.open_dataset(first["statics"]) as ds:
            if (not {"phi_s", "lsm"} <= set(ds.variables)
                    or any(not np.array_equal(x, y) for x, y in zip(grid, _grid(ds)))):
                raise ValueError("Check phi_s, lsm and the static field grid")
    suffix = f" on {device}" if check_device else " (device check deferred to worker)"
    print(f"Input check passed for {len(paths)} member files{suffix}.", flush=True)


def selected(cfg, directory, *, training=False):
    """Reuse the training CLI's checksums and verify the transition's AE dependencies."""
    records = {k: completed(cfg, directory, k) for k in STAGES}
    inputs = records["diffusion"]["inputs"]
    if training and inputs["sources"] != source_info(cfg):
        raise ValueError(f"Training files have changed for {directory}")
    if cfg["co2"]:
        info = Path(cfg["co2"]).stat()
        if [info.st_size, info.st_mtime_ns] != inputs["sources"]["co2"]:
            raise ValueError(f"CO2 file differs from training for {directory}")
    for name in ("atmosphere", "ocean"):
        if (inputs[name] != records[name]["sha256"]
                or inputs["sources"] != records[name]["inputs"]["sources"]):
            raise ValueError(f"Diffusion and {name} checkpoints do not match in {directory}")
    return {k: v["sha256"]["model.pt"] for k, v in records.items()}


def status(jobs):
    trained = starts = 0
    for case, cfg, directory in jobs:
        done = [s for s in STAGES if (directory / s / "selection.json").exists()]
        if len(done) == len(STAGES):
            selected(cfg, directory)
            trained += 1
        forecasts = sum((directory / "rollouts" / f"from_{y}" / "verified.json").exists()
                        for y in STARTS)
        starts += forecasts
        print(f"{case.case_id:37} stages {len(done)}/3  rollout starts {forecasts}/2")
    print(f"{trained}/{len(jobs)} trained, {starts * len(trajectories())} trajectories recorded.")


def train(output, jobs):
    for i, (case, cfg, directory) in enumerate(jobs, 1):
        path = output / "plan" / (case.case_id + ".yaml")
        print(f"[{i}/{len(jobs)}] {case.case_id}", flush=True)
        if (directory / "diffusion/selection.json").exists():
            selected(cfg, directory, training=True)
            print("Reusing verified training stages.", flush=True)
            continue
        for stage in STAGES:
            # A fresh process lets macOS reclaim all unified memory before the next stage.
            subprocess.run([sys.executable, "-m", "monthly_diffusion.training.cli",
                            stage, "--config", str(path)], check=True)
        selected(cfg, directory, training=True)


def evaluation_paths(args, members=None):
    result = {}
    for member in members or evaluation_members():
        if args.eval_data:
            path = Path(args.eval_data.format(member=member)).expanduser().resolve()
        else:
            cfg, _, _ = load_config(args.config, member=member, data_root=args.data_root)
            path = Path(cfg["data"])
        result[member] = path
    training_paths = {Path(load_config(args.config, member=f"r{i}i1p1f1",
                                      data_root=args.data_root)[0]["data"]) for i in range(1, 6)}
    if training_paths.intersection(result.values()):
        raise ValueError("A held-out file is also a training input")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "prepare", "check", "train", "status",
                                            "check-rollout", "rollout"))
    parser.add_argument("--config", type=Path, default=TEMPLATE, help="Base training YAML")
    parser.add_argument("--data-root", help="Override data_root in the training YAML")
    parser.add_argument("--output-root", help="Default: verification/ under the training output root")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--case", action="append", help="Run one listed ID. Repeat to select several.")
    parser.add_argument("--eval-data", help="Optional held-out member path template containing {member}")
    args = parser.parse_args(argv)
    output, jobs = plan(args)
    print("Campaign output:", output)
    if args.command == "plan":
        return show(jobs)
    if args.command == "status":
        return status(jobs)
    rollout = args.command in ("check-rollout", "rollout")
    paths = evaluation_paths(args) if rollout else None
    if args.command != "prepare":
        check_inputs(jobs, paths)
    if args.command in ("check", "check-rollout"):
        return
    with stage_lock(output):
        prepare(output, jobs)
        print(f"Configured {len(jobs)} fits in {output / 'plan'}", flush=True)
        if args.command == "train":
            train(output, jobs)
        elif rollout:
            models = [selected(cfg, folder) for _, cfg, folder in jobs]
            for (case, cfg, folder), hashes in zip(jobs, models):
                print("Evaluating", case.case_id, flush=True)
                forecast(folder, cfg, hashes, paths, STARTS)


if __name__ == "__main__":
    main()
