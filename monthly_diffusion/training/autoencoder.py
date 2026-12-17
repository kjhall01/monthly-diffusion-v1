"""Beta-VAE reconstruction, selection and export of chronological posterior means."""

from functools import partial
import logging

import torch
from torch.utils.data import DataLoader

from .. import Autoencoder, Preprocessor
from .data import month_ids, open_fields, prepare_fields
from .fit import fit

log = logging.getLogger("monthly_diffusion.training")


def vae_step(ae, batch, stats, *, component, beta):
    x, raw, month, ppm = batch
    pr = ae.preprocessor
    co2 = (ppm[:, None] / 280).log()
    mask = pr.node_mask(x)
    mu, log_var = ae.encode(x, month, co2, mask=mask)
    z = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)
    pred = ae.decode(z, month, co2, mask=mask)

    mse = stats.errors(component, "sample", pr, pred, x, raw).mean()
    kl = 0.5 * (mu.square() + log_var.expm1() - log_var).mean()
    metrics = {"loss": mse + beta * kl, "mse": mse, "kl": kl}
    if not ae.training:
        recon = ae.decode(mu, month, co2, mask=mask)
        metrics["mean_mse"] = stats.errors(component, "mean", pr, recon, x, raw).mean()
    return metrics


@torch.no_grad()
def encode_months(ae, dataset, ids, batch_size, device):
    means = []
    for x, _, month, ppm in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        co2 = (ppm[:, None].to(device) / 280).log()
        mu, _ = ae.encode(x.to(device), month.to(device), co2)
        means.append(mu.cpu())
    mu = torch.cat(means)
    if not torch.isfinite(mu).all():
        raise FloatingPointError("Nonfinite posterior means")
    return dict(mu=mu, month_id=ids, months=dataset.tensors[2], ppm=dataset.tensors[3])


def train(component, cfg, opt, directory):
    log.info("Fitting %s preprocessor on training months only", component)
    with open_fields(cfg) as (splits, statics):
        pr = Preprocessor.from_config(splits["train"][0], cfg[component + "_preprocessor"],
                                      statics=statics)
        datasets = {k: prepare_fields(pr, ds, ppm) for k, (ds, ppm) in splits.items()}
        ids = {k: torch.from_numpy(month_ids(ds.time)) for k, (ds, _) in splits.items()}

    ae = Autoencoder.from_config(cfg["autoencoder_config"], preprocessor=pr)
    log.info("%d train, %d validation months. Variables %s",
             len(datasets["train"]), len(datasets["valid"]), ", ".join(pr.variables))
    step = partial(vae_step, component=component, beta=opt["beta"])
    result = fit(ae, datasets, step, selection="loss", cfg=cfg, opt=opt, directory=directory)

    # Re-encode in chronological order with the selected EMA, never the final online model.
    cache = {k: encode_months(ae, ds, ids[k], opt["batch_size"], cfg["device"])
             for k, ds in datasets.items()}
    torch.save(cache, directory / "latents.pt")
    return result
