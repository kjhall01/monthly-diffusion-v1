"""Fixed-CO2 controls and a paired historical/SSP3-7.0 experiment on selected fits."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import xarray as xr

from campaign import run
from monthly_diffusion import rollout
from monthly_diffusion.training.cli import stage_lock

TRANSIENT = "historical-ssp370"
START = {"piControl": 1850, "pdControl": 2014, TRANSIENT: 1850}
DEFAULT_CASE = "reanalysis_matched_r1_s20260716"


@dataclass(frozen=True)
class Design:
    members: int = 5
    control_years: int = 500
    names: tuple = tuple(START)

    def __post_init__(self):
        if not 1 <= self.members <= len(rollout.evaluation_members()):
            raise ValueError("Choose 1 to 16 members per ensemble")
        if self.control_years < 1:
            raise ValueError("Control duration must be positive")
        if not self.names or set(self.names) - START.keys() or len(set(self.names)) != len(self.names):
            raise ValueError("Choose distinct experiment names")

    @property
    def heldout(self):
        return rollout.evaluation_members()[:self.members]

    def rows(self, name):
        """A shares r6. B uses one IC per member. Keep each noise stream stable across fits."""
        base_a, base_b = rollout.BASE_SEEDS
        ensembles = [("B", base_b)] if name == TRANSIENT else [("A", base_a), ("B", base_b)]
        rows = []
        for ensemble, base in ensembles:
            for i, member in enumerate(self.heldout, 1):
                initial = self.heldout[0] if ensemble == "A" else member
                rows.append(dict(ensemble=ensemble, realization=i, member=initial,
                                 noise_member=member, noise_base_seed=base,
                                 seed=rollout.trajectory_seed(base, member)))
        return rows

    def forcing_periods(self):
        periods = {START[name]: f"{START[name]}-12" for name in self.names}
        if TRANSIENT in self.names:
            periods[1850] = "2100-12"
        return periods

    def schedule(self, name, co2):
        if name == TRANSIENT:
            return rollout.forcing(co2, START[name])
        return rollout.control_forcing(co2, START[name], self.control_years)

    def archive(self, folder, name):
        suffix = "" if name == TRANSIENT else f"-{self.control_years}y"
        return folder / "experiments" / name / f"n{self.members:02d}{suffix}"


def add_options(parser):
    parser.add_argument("--members", type=int, help="Size of each ensemble (default 5, maximum 16)")
    parser.add_argument("--control-years", type=int, help="Generated years per control (default 500)")
    parser.add_argument("--experiment", action="append", choices=tuple(START),
                        help="Repeat to select multiple experiments. Default runs all three.")
    parser.add_argument("--eval-data", help="Held-out NetCDF template containing {member}")


def design_from_args(args):
    return Design(members=Design.members if args.members is None else args.members,
                  control_years=Design.control_years if args.control_years is None else args.control_years,
                  names=tuple(args.experiment or START))


def show(jobs, design):
    total = 0
    unit = "year" if design.control_years == 1 else "years"
    for name in design.names:
        n = len(design.rows(name))
        total += n
        forcing = ("monthly CO2 through 2100-12, B" if name == TRANSIENT else
                   f"{design.control_years} {unit} at {START[name]} mean CO2, A + B")
        print(f"{name:18} {n:2} trajectories per fit, {forcing}")
    fits = "fit" if len(jobs) == 1 else "fits"
    print(f"{len(jobs)} selected {fits}, {total * len(jobs)} trajectories. No training.")
    print("Held-out members:", ", ".join(design.heldout))
    for case, _, folder in jobs:
        print(case.case_id, "->", folder / "experiments")


def preflight(args, jobs, design, *, check_device=True):
    """Check only the requested members, months and completed fits. Freeze inputs for PBS."""
    paths = run.evaluation_paths(args, design.heldout)
    run.check_inputs(jobs, paths, check_device=check_device, forcing_periods=design.forcing_periods())
    inputs = rollout.input_identity(jobs[0][1], paths)
    models = {case.case_id: run.selected(cfg, folder) for case, cfg, folder in jobs}
    return dict(design=asdict(design), inputs=inputs, models=models)


def archives(cfg, folder, case_id, spec):
    design = Design(**spec["design"])
    with xr.open_dataset(cfg["co2"]) as co2:
        for name in design.names:
            schedule = design.schedule(name, co2)
            ppm = None if name == TRANSIENT else float(schedule[2][2])
            provenance = dict(**spec["inputs"], models=spec["models"][case_id],
                              experiment=name, fixed_co2_ppm=ppm, case_id=case_id)
            yield (design.archive(folder, name), START[name], schedule, provenance, design.rows(name))


def pending(jobs, spec):
    """Read-only archive check, including checksums, before requesting a node."""
    slots = []
    for slot, (case, cfg, folder) in enumerate(jobs):
        # Each CUDA worker has exactly one visible device.
        device = {"cuda": "cuda:0", "mps": "mps:0"}.get(cfg["device"], cfg["device"])
        for path, year, schedule, provenance, rows in archives(cfg, folder, case.case_id, spec):
            dates = schedule[0]
            identity = rollout.archive_identity(provenance, rows, year, dates,
                                                rollout.evaluation_timesteps(), device)
            done, months = False, 0
            if (path / "index.json").exists():
                index = rollout.open_archive(path, identity)
                done = rollout.verified(path, index, len(dates) - 2)
                chunks = max(0, len(index["files"]) - 1)
                months = min(12 * chunks, len(dates) - 2)
            elif (path / "verified.json").exists() or any(path.glob("*.pt")):
                raise ValueError(f"Missing archive index in {path}")
            state = "verified" if done else f"pending ({months}/{len(dates) - 2} months)"
            print(case.case_id, provenance["experiment"], state)
            if not done and slot not in slots:
                slots.append(slot)
    return slots


def execute(case_id, cfg, folder, spec):
    """Run one fitted emulator, batching A and B together for each control."""
    paths = {m: Path(row[0]) for m, row in spec["inputs"]["sources"].items()}
    if (rollout.input_identity(cfg, paths) != spec["inputs"]
            or run.selected(cfg, folder) != spec["models"][case_id]):
        raise ValueError(f"Inputs or selected models changed for {case_id}")
    aes, model = rollout.load_models(folder, cfg)
    for path, year, schedule, provenance, rows in archives(cfg, folder, case_id, spec):
        print(f"{case_id} {provenance['experiment']} -> {path}", flush=True)
        rollout.run_start(path, aes, model, paths, year, schedule, provenance,
                          cfg["batch_size"], rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "check", "run", "status"))
    parser.add_argument("--config", type=Path, default=run.TEMPLATE)
    parser.add_argument("--data-root")
    parser.add_argument("--output-root", help="Existing verification root with selected models")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", action="append", help=f"Repeatable. Default {DEFAULT_CASE}")
    selection.add_argument("--all-fits", action="store_true", help="Select all 40 campaign fits")
    add_options(parser)
    args = parser.parse_args(argv)
    design = design_from_args(args)
    if not args.case and not args.all_fits:
        args.case = [DEFAULT_CASE]
    output, jobs = run.plan(args)
    show(jobs, design)
    if args.command == "plan":
        return
    spec = preflight(args, jobs, design, check_device=args.command != "status")
    if args.command != "run":
        pending(jobs, spec)
        return
    with stage_lock(output):
        for slot in pending(jobs, spec):
            case, cfg, folder = jobs[slot]
            execute(case.case_id, cfg, folder, spec)


if __name__ == "__main__":
    main()
