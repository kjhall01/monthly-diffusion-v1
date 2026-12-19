"""Paired verification forecasts from two observed months, with restartable latent archives."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from . import Autoencoder, CoupledLatentDiffusion
from .diffusion import ar1_noise
from .sampler import TIMESTEPS
from .training.cli import digest
from .training.data import align_co2, month_features, select_period

COMPONENTS = ("atmosphere", "ocean")
BASE_SEEDS = (20261123, 20261124)


def evaluation_members():
    return tuple(f"r{i}i1p1f1" for i in range(6, 22))


def trajectory_seed(base, member):
    """Stable stream ID for one noise draw across fits and forcing scenarios."""
    message = json.dumps([base, member], sort_keys=True).encode()
    return int(sha256(message).hexdigest()[:8], 16)


def trajectories(members=None):
    """Each member gets two independent streams paired across all fits and starts."""
    return [dict(member=member, noise_base_seed=base, seed=trajectory_seed(base, member))
            for member in members or evaluation_members() for base in BASE_SEEDS]


def evaluation_timesteps():
    """Split each of the six training sampler intervals into five subintervals."""
    grid = [np.linspace(a, b, 6)[:-1] for a, b in zip(TIMESTEPS, TIMESTEPS[1:])]
    return tuple(map(int, np.rint(np.concatenate([*grid, [0]]))))


def forcing(source, year, end="2100-12"):
    dates = np.arange(np.datetime64(f"{year}-01"), np.datetime64(end) + np.timedelta64(1, "M"),
                      dtype="datetime64[M]")
    time = xr.DataArray(dates.astype("datetime64[ns]"), dims="time")
    return dates.astype(str).tolist(), month_features(time), align_co2(source, time)


def control_forcing(source, year, years):
    """Two observed months followed by exactly 12 * years fixed-CO2 forecasts."""
    _, calendar, observed = forcing(source, year, end=f"{year}-12")
    n = 12 * years + 2
    # Month resolution works past 2262. Never cast these synthetic dates to ns.
    dates = np.datetime64(f"{year}-01", "M") + np.arange(n)
    ppm = observed.mean().expand(n).clone()
    ppm[:2] = observed[:2]  # identical encoding to the paired transient start
    return dates.astype(str).tolist(), calendar.repeat(years + 1, 1)[:n], ppm


def encode_initial(aes, transition, paths, year, months, ppm, rows=None):
    """Read exactly January and February. Use the training preprocessor for each AE."""
    rows = trajectories(paths) if rows is None else rows
    history = {c: {} for c in COMPONENTS}
    for member, path in paths.items():
        with xr.open_dataset(path, cache=False) as source:
            ds = select_period(source, [f"{year}-01", f"{year}-02"])
            if "ohc300_700" in ds and "ohc700_minus_ohc300" not in ds:
                ds = ds.rename({"ohc300_700": "ohc700_minus_ohc300"})
            for name, ae in aes.items():
                pr = ae.preprocessor
                x = pr.scale(pr.apply_transforms(pr.to_graph(ds)))
                mu, _ = ae.encode(x, months[:2], (ppm[:2, None] / 280).log())
                history[name][member] = transition.normalize(name, mu)
    return {name: torch.stack([values[r["member"]] for r in rows], 1)
            for name, values in history.items()}


def decode(ae, transition, component, latents, months, ppm):
    """Decode normalized latents for one trajectory in physical units."""
    z = transition.denormalize(component, latents)
    prediction = ae.decode(z, months, (ppm[:, None] / 280).log())
    pr = ae.preprocessor
    return pr.invert_transforms(pr.invert_scale(prediction))


def advance(model, history, noise, generators, calendar, ppm):
    """One vectorized forecast month. Each row has its own reproducible CPU RNG."""
    contexts, terminal = [], []
    for name in COMPONENTS:
        previous, current = history[name][-2:]
        contexts.append(torch.cat((current, previous), -1))
        draws = [torch.randn(current.shape[1:], generator=g) for g in generators]
        terminal.append(ar1_noise(current, noise.get(name), tau_months=getattr(model, name + "_tau"),
                                  innovation=torch.stack(draws).to(current)))
    a, o, na, no = model.sample(calendar.expand(len(generators), -1), *contexts,
                                noise=terminal, co2=ppm)
    return {"atmosphere": a, "ocean": o}, {"atmosphere": na, "ocean": no}


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def record(directory, index, name, payload):
    tmp = directory / "pending.pt"
    torch.save(payload, tmp)
    path = directory / name
    tmp.replace(path)
    index["files"][name] = digest(path)
    atomic_json(directory / "index.json", index)


def open_archive(directory, identity):
    directory.mkdir(parents=True, exist_ok=True)
    index_path = directory / "index.json"
    if not index_path.exists():
        if any(directory.glob("*.pt")):
            raise ValueError(f"Missing archive index in {directory}")
        atomic_json(index_path, dict(identity=identity, files={}))
    index = json.loads(index_path.read_text())
    if index["identity"] != identity:
        raise ValueError(f"Rollout inputs or settings changed in {directory}")
    for i, (name, checksum) in enumerate(index["files"].items()):
        expected = "initial.pt" if i == 0 else f"chunk-{i-1:05d}.pt"
        if name != expected or digest(directory / name) != checksum:
            raise ValueError(f"Missing, reordered or changed archive data in {directory / name}")
    return index


def verify_decoding(aes, model, history, months, ppm, batch_size):
    """Verify every trajectory's final chunk without retaining physical grids."""
    for name, ae in aes.items():
        pr = ae.preprocessor
        for row in range(history[name].shape[1]):
            for start in range(0, len(months), batch_size):
                sl = slice(start, start + batch_size)
                raw = decode(ae, model, name, history[name][sl, row], months[sl], ppm[sl])
                if not torch.equal(torch.isfinite(raw), pr.valid_mask.expand_as(raw)):
                    raise FloatingPointError(f"Invalid decoded {name} support in trajectory {row}")


def archive_identity(provenance, rows, year, dates, timesteps, device):
    return dict(provenance, trajectories=rows, start_year=year, end=dates[-1],
                timesteps=list(timesteps), device=str(device), torch_version=str(torch.__version__))


def verified(directory, index, predicted_months):
    marker = directory / "verified.json"
    if not marker.exists():
        return False
    receipt = json.loads(marker.read_text())
    if (receipt["index_sha256"] != digest(directory / "index.json")
            or receipt["predicted_months"] != predicted_months
            or receipt["trajectories"] != len(index["identity"]["trajectories"])
            or len(index["files"]) != 1 + (predicted_months + 11) // 12):
        raise ValueError(f"Invalid verification receipt for {directory}")
    return True


@torch.inference_mode()
def run_start(directory, aes, model, paths, year, schedule, provenance, batch_size, *, rows=None):
    """Commit one chunk every twelve months. Resume with both histories, noise and RNG."""
    dates, months, ppm = schedule
    device = model.atmosphere_mean.device
    rows = trajectories(paths) if rows is None else rows
    identity = archive_identity(provenance, rows, year, dates, model.sampler_timesteps, device)
    index = open_archive(directory, identity)
    marker = directory / "verified.json"
    count = len(index["files"]) - 1
    if verified(directory, index, len(dates) - 2):
        print(f"Reusing verified forecasts from {year}", flush=True)
        return

    generators = [torch.Generator().manual_seed(row["seed"]) for row in rows]
    months, ppm = months.to(device), ppm.to(device)
    if count < 0:
        initial = encode_initial(aes, model, paths, year, months, ppm, rows)
        if not all(torch.isfinite(z).all() for z in initial.values()):
            raise FloatingPointError("Nonfinite initial history")
        record(directory, index, "initial.pt", dict(
            dates=dates[:2], ppm=ppm[:2].cpu().clone(), noise={}, next_month=2,
            rng=[g.get_state() for g in generators], **{k: z.cpu() for k, z in initial.items()}))
        count = 0

    last = next(reversed(index["files"]))
    saved = torch.load(directory / last, weights_only=True, map_location="cpu")
    first = min(2 + 12 * count, len(dates))
    if saved["next_month"] != first or saved["dates"][-2:] != dates[first-2:first]:
        raise ValueError("Restart chronology differs from the planned forecast")
    for generator, state in zip(generators, saved["rng"], strict=True):
        generator.set_state(state)
    history = {k: saved[k].to(device) for k in COMPONENTS}
    noise = {k: v.to(device) for k, v in saved["noise"].items()}
    for begin in range(first, len(dates), 12):
        end = min(begin + 12, len(dates))
        chunk = {c: [] for c in COMPONENTS}
        for i in range(begin, end):
            calendar = torch.cat((months[i-1], months[i-2], months[i]), dim=-1)
            values, noise = advance(model, history, noise, generators, calendar, ppm[i])
            for name, z in values.items():
                history[name] = torch.stack((history[name][-1], z))
                chunk[name].append(z)
        history = {k: torch.stack(v) for k, v in chunk.items()}
        if not all(torch.isfinite(z).all() for z in (*history.values(), *noise.values())):
            raise FloatingPointError(f"Nonfinite forecast in {dates[begin]} to {dates[end-1]}")
        record(directory, index, f"chunk-{count:05d}.pt", dict(
            dates=dates[begin:end], ppm=ppm[begin:end].cpu().clone(), next_month=end,
            noise={k: v.cpu() for k, v in noise.items()}, rng=[g.get_state() for g in generators],
            **{k: z.cpu() for k, z in history.items()}))
        count += 1
        if count % 10 == 0 or end == len(dates):
            print(f"{year} start, {len(rows)} trajectories through {dates[end-1]}", flush=True)

    n = len(history["atmosphere"])
    verify_decoding(aes, model, history, months[-n:], ppm[-n:], batch_size)
    atomic_json(marker, dict(index_sha256=digest(directory / "index.json"),
                             trajectories=len(rows), predicted_months=len(dates) - 2,
                             variables={k: list(ae.preprocessor.variables) for k, ae in aes.items()}))


def load_models(directory, cfg):
    """Load a selected fit once for a group of forecasts."""
    device = cfg["device"]
    if cfg["threads"]:
        torch.set_num_threads(cfg["threads"])
    aes = {c: Autoencoder.load(directory / c / "model.pt", device=device) for c in COMPONENTS}
    transition = CoupledLatentDiffusion.load(directory / "diffusion/model.pt", device=device)
    transition.sampler_timesteps = evaluation_timesteps()
    return aes, transition


def input_identity(cfg, paths):
    sources = {m: [str(path), path.stat().st_size, path.stat().st_mtime_ns] for m, path in paths.items()}
    return dict(sources=sources, co2_sha256=digest(Path(cfg["co2"])))


def forecast(directory, cfg, model_hashes, paths, starts):
    """Evaluate a selected fit with a fresh observed history for each start year."""
    aes, transition = load_models(directory, cfg)
    identity = dict(models=model_hashes, **input_identity(cfg, paths))
    with xr.open_dataset(cfg["co2"]) as co2:
        for year in starts:
            run_start(directory / "rollouts" / f"from_{year}", aes, transition, paths,
                      year, forcing(co2, year), identity, cfg["batch_size"])
