"""Monthly NetCDF boundaries. All minibatches thereafter are torch tensors."""

from contextlib import ExitStack, contextmanager
from datetime import date

import numpy as np
import torch
import xarray as xr
from torch.utils.data import TensorDataset


def month_id(value):
    """Map a YAML year-month or ISO date onto a calendar-independent axis."""
    text = str(value)
    day = date.fromisoformat(text + "-01" if len(text) == 7 else text)
    return 12 * day.year + day.month - 1


def month_ids(time):
    return np.asarray(12 * time.dt.year + time.dt.month - 1, dtype=np.int64)


def month_features(time):
    phase = torch.tensor(time.dt.month.values - 1, dtype=torch.float32) * (2 * torch.pi / 12)
    return torch.stack((phase.sin(), phase.cos()), dim=-1)


def select_period(ds, bounds):
    start, end = map(month_id, bounds)
    ids = month_ids(ds.time)
    indices = np.flatnonzero((ids >= start) & (ids <= end))
    if (start > end or not np.array_equal(ids[indices], np.arange(start, end + 1))
            or not np.all(np.diff(indices) == 1)):
        raise ValueError(f"Expected one field per month in chronological order for {bounds}")
    return ds.isel(time=slice(indices[0], indices[-1] + 1))


def align_co2(source, time):
    if "co2" not in source or source.co2.dims != ("time",):
        raise ValueError("Expected monthly co2(time) in ppm")
    if source.co2.attrs.get("units", "ppm").lower() not in ("ppm", "ppmv", "1e-6", "1.e-6"):
        raise ValueError("Supply CO2 in ppm")
    ids = month_ids(source.time)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate months in CO2 forcing")
    lookup = dict(zip(ids, source.co2.values))
    values = torch.tensor([lookup.get(t, np.nan) for t in month_ids(time)], dtype=torch.float32)
    if not torch.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Need finite positive CO2 for every requested month")
    return values


@contextmanager
def open_fields(cfg):
    with ExitStack() as files:
        ds = files.enter_context(xr.open_dataset(cfg["data"], cache=False))
        if "ohc300_700" in ds and "ohc700_minus_ohc300" not in ds:
            ds = ds.rename({"ohc300_700": "ohc700_minus_ohc300"})
        co2 = files.enter_context(xr.open_dataset(cfg["co2"])) if cfg["co2"] else ds
        statics = files.enter_context(xr.open_dataset(cfg["statics"])) if cfg["statics"] else None
        splits = {}
        for split in ("train", "valid"):
            part = select_period(ds, cfg[split + "_times"])
            splits[split] = (part, align_co2(co2, part.time))
        yield splits, statics


def prepare_fields(pr, ds, ppm):
    """Keep original targets, including exact zeros lost to transform clipping."""
    raw = pr.to_graph(ds)
    x = torch.empty_like(raw)
    for source, dest in zip(raw.split(12), x.split(12)):
        dest.copy_(pr.scale(pr.apply_transforms(source)))
    return TensorDataset(x, raw, month_features(ds.time), ppm)


def windows(atmosphere, ocean, months, ppm, steps):
    """Two observed states followed by H targets. Call once per split."""
    if len(ppm) < steps + 2:
        raise ValueError(f"Need at least {steps + 2} consecutive months per split")
    return TensorDataset(*(
        t.unfold(0, steps + 2, 1).movedim(-1, 1)
        for t in (atmosphere, ocean, months, ppm)
    ))
