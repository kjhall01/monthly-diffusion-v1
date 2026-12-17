"""Fit the coupled transition on selected posterior means, with optional field verification."""

from functools import partial
import logging

import numpy as np
import torch

from .. import Autoencoder, CoupledLatentDiffusion
from ..losses import rollout_loss
from .data import month_ids, open_fields, prepare_fields, windows
from .fit import fit

log = logging.getLogger("monthly_diffusion.training")
COMPONENTS = ("atmosphere", "ocean")


def calibrate_tau(z, ids):
    """Remove a monthly climatology and linear trend only for the memory estimate."""
    values = z.double().flatten(1).numpy()
    design = np.column_stack((np.eye(12)[ids.numpy() % 12], np.linspace(-1, 1, len(z))))
    coeff, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    if rank != 13 or len(z) <= 13:
        raise ValueError("Need more than 13 training months to fit AR(1) memory or set tau explicitly")
    residual = values - design @ coeff
    x, y = residual[:-1], residual[1:]
    norm = np.sqrt(np.sum(x*x) * np.sum(y*y))
    rho = float(np.sum(x*y) / norm) if norm else np.nan
    if not 0 < rho < 1:
        raise ValueError(f"Lag-one correlation {rho} has no positive AR(1) timescale. "
                         "Check the training data or specify a fixed tau.")
    return float(-1 / np.log(rho))


def prepare_latents(caches, config, steps):
    """Fit channel moments on training means across time and mesh nodes."""
    a, o = (caches[c] for c in COMPONENTS)
    for split in ("train", "valid"):
        for name in ("month_id", "months", "ppm"):
            if not torch.equal(a[split][name], o[split][name]):
                raise ValueError(f"Misaligned {split} {name} in selected AE caches")
        if a[split]["mu"].shape[:2] != o[split]["mu"].shape[:2]:
            raise ValueError("Latent time and mesh dimensions must agree")
        if not torch.all(torch.diff(a[split]["month_id"]) == 1):
            raise ValueError("Nonconsecutive months in latent cache")

    kwargs = dict(config, n_latent_tokens=a["train"]["mu"].size(1))
    moments = {}
    for name, cache in caches.items():
        mu = cache["train"]["mu"].double()
        mean = mu.mean((0, 1)).float()
        std = mu.std((0, 1), correction=0).float().clamp_min(1e-4)
        moments[name] = mean, std
        kwargs[name + "_latent_channels"] = mu.size(-1)
        if kwargs.get(name + "_tau") is None:
            z = (cache["train"]["mu"] - mean) / std
            kwargs[name + "_tau"] = calibrate_tau(z, cache["train"]["month_id"])
        log.info("%s AR(1) timescale %.5g months", name, kwargs[name + "_tau"])

    model = CoupledLatentDiffusion(**kwargs)
    for name, (mean, std) in moments.items():
        getattr(model, name + "_mean").copy_(mean)
        getattr(model, name + "_std").copy_(std)

    datasets = {}
    for split in ("train", "valid"):
        datasets[split] = windows(
            model.normalize("atmosphere", a[split]["mu"]),
            model.normalize("ocean", o[split]["mu"]),
            a[split]["months"], a[split]["ppm"], steps,
        )
    return model, datasets


def validation_fields(cfg, root, reference):
    """Observed fields for diagnostics only. No target masks go into the decoder."""
    fields = {}
    with open_fields(cfg) as (splits, _):
        ds, ppm = splits["valid"]
        if (not torch.equal(torch.from_numpy(month_ids(ds.time)), reference["month_id"])
                or not torch.equal(ppm, reference["ppm"])):
            raise ValueError("Validation data and latent cache differ")
        for name in COMPONENTS:
            ae = Autoencoder.load(root / name / "model.pt")
            x, raw, _, _ = prepare_fields(ae.preprocessor, ds, ppm).tensors
            fields[name] = ae.requires_grad_(False).to(cfg["device"]), x, raw
    return fields


def diffusion_step(model, batch, stats, *, weight, fields, valid_windows):
    a, o, months, ppm = batch
    # Validation is chronological. Decode one fixed draw per window, at every lead.
    decode = bool(fields) and not model.training and stats.count < valid_windows
    result = rollout_loss(model, a, o, months, co2=ppm, loss_weight=weight,
                          return_forecasts=decode)
    if not decode:
        return result.metrics()

    loss, forecasts = result
    for lead, pair in enumerate(forecasts, start=1):
        target = lead + 1  # positions 0 and 1 are the two observed states
        start = stats.count + target
        for name, z in zip(COMPONENTS, pair):
            ae, x, raw = fields[name]
            pred = ae.decode(model.denormalize(name, z), months[:, target],
                             (ppm[:, target, None] / 280).log())
            sl = slice(start, start + len(z))
            stats.errors(name, "forecast", ae.preprocessor, pred,
                         x[sl].to(z.device), raw[sl].to(z.device), lead)
    return loss.metrics()


def train(cfg, opt, directory):
    root = directory.parent
    caches = {c: torch.load(root / c / "latents.pt", weights_only=True, map_location="cpu")
              for c in COMPONENTS}
    model, datasets = prepare_latents(caches, cfg["diffusion_config"], opt["rollout_steps"])
    fields = {}
    if opt["decoded_validation"]:
        fields = validation_fields(cfg, root, caches["atmosphere"]["valid"])
    step = partial(diffusion_step, weight=opt["loss_weight"], fields=fields,
                   valid_windows=len(datasets["valid"]))
    log.info("%d training and %d validation windows, %d forecast steps",
             len(datasets["train"]), len(datasets["valid"]), opt["rollout_steps"])
    result = fit(model, datasets, step, selection="transition", cfg=cfg, opt=opt, directory=directory)
    return dict(result, atmosphere_tau=model.atmosphere_tau, ocean_tau=model.ocean_tau)
