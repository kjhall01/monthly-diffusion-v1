"""Shared epoch loop. Each scientific step returns scalar batch means including loss."""

import csv
from contextlib import contextmanager
import logging
import math
from time import perf_counter

import torch
from torch.utils.data import DataLoader

log = logging.getLogger("monthly_diffusion.training")


def append_rows(path, rows):
    if not rows:
        return
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)


class Epoch:
    """Pool MSE by sample count before taking roots, also for short final batches."""

    def __init__(self):
        self.count = 0
        self.sums = {}
        self.fields = {}

    def add(self, n, values):
        self.count += n
        for key, value in values.items():
            self.sums[key] = self.sums.get(key, 0) + n * value.detach()

    def averages(self):
        values = {k: float(v / self.count) for k, v in self.sums.items()}
        if not all(map(math.isfinite, values.values())):
            raise FloatingPointError(f"Nonfinite epoch metrics {values}")
        return values

    def errors(self, component, kind, pr, pred, x, raw, lead=0):
        """Return differentiable standardized MSE. Physical metrics have no gradient."""
        mse = pr.weighted_mse(pred, x)
        with torch.no_grad():
            physical = pr.invert_transforms(pr.invert_scale(pred))
            pair = torch.stack((mse.detach(), pr.weighted_mse(physical, raw)))
            key = component, kind, lead
            total, count, _ = self.fields.get(key, (0, 0, pr))
            self.fields[key] = total + len(x) * pair, count + len(x), pr
        return mse

    def rows(self, epoch, split):
        rows = []
        for (component, kind, lead), (total, count, pr) in self.fields.items():
            rms = (total / count).sqrt().cpu()
            if not torch.isfinite(rms).all():
                raise FloatingPointError(f"Nonfinite {component} {kind} field metrics")
            for i, name in enumerate(pr.variables):
                rows.append(dict(epoch=epoch, split=split, component=component, kind=kind,
                                 lead_months=lead, variable=name, units=pr.attrs[name].get("units", ""),
                                 rmse=float(rms[1, i]), nrmse=float(rms[0, i]), samples=count))
        return rows


class EMA:
    """Average trainable weights only. Geometry and fitted statistics stay fixed."""

    def __init__(self, model, decay):
        self.decay = decay
        self.params = list(model.parameters())
        self.shadow = [p.detach().clone() for p in self.params]
        self.step = 0

    @torch.no_grad()
    def update(self):
        self.step += 1
        decay = min(self.decay, (1 + self.step) / (10 + self.step))
        for avg, p in zip(self.shadow, self.params):
            avg.lerp_(p, 1 - decay)

    @contextmanager
    def applied(self):
        with torch.no_grad():
            online = [p.detach().clone() for p in self.params]
            try:
                for p, avg in zip(self.params, self.shadow):
                    p.copy_(avg)
                yield
            finally:
                for p, saved in zip(self.params, online):
                    p.copy_(saved)


HISTORIES = ("history.csv", "fields.csv")


def save_progress(directory, **state):
    """An epoch is committed when the atomic checkpoint includes its CSV offsets."""
    state["offsets"] = {name: (directory / name).stat().st_size for name in HISTORIES
                        if (directory / name).exists()}
    torch.save(state, directory / "latest.tmp")
    (directory / "latest.tmp").replace(directory / "latest.pt")


def restore_progress(directory, model, optimizer, ema):
    path = directory / "latest.pt"
    state = {}
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        model.load_state_dict(state.pop("model"))
        optimizer.load_state_dict(state.pop("optimizer"))
        ema.step = state.pop("step")
        for avg, saved in zip(ema.shadow, state.pop("ema")):
            avg.copy_(saved)
        log.info("Continuing after epoch %d", state["epoch"])
    # A job can stop between appending a CSV and publishing the checkpoint.
    offsets = state.get("offsets", {})
    for name in HISTORIES:
        csv_path = directory / name
        size = offsets.get(name, 0)
        if size and (not csv_path.exists() or csv_path.stat().st_size < size):
            raise ValueError(f"Missing history rows in {csv_path}")
        if csv_path.exists():
            with csv_path.open("rb+") as stream:
                stream.truncate(size)
    return state


def fit(model, datasets, batch_step, *, selection, cfg, opt, directory):
    """Select the lowest validation score. min_delta only controls patience."""
    train = DataLoader(datasets["train"], batch_size=opt["batch_size"], shuffle=True)
    valid = DataLoader(datasets["valid"], batch_size=opt["batch_size"], shuffle=False)
    model.to(cfg["device"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt["learning_rate"],
                                  weight_decay=opt["weight_decay"], eps=opt["eps"])
    ema = EMA(model, opt["ema_decay"])
    state = restore_progress(directory, model, optimizer, ema)
    epoch = state.get("epoch", 0)
    best = state.get("best", math.inf)
    patience_best = state.get("patience_best", math.inf)
    stale = state.get("stale", 0)
    selected = state.get("selected", 0)
    best_weights = state.get("best_weights")
    # Restarting an epoch or changing validation draws cannot shift the training stream.
    generator = torch.Generator().manual_seed(cfg["seed"])
    seeds = torch.randint(0, 2**63 - 1, (opt["epochs"],), generator=generator)

    while epoch < opt["epochs"] and stale < opt["patience"]:
        start = perf_counter()
        torch.manual_seed(int(seeds[epoch]))
        epoch += 1
        model.train()
        training, validation = Epoch(), Epoch()
        for batch in train:
            optimizer.zero_grad(set_to_none=True)
            batch = tuple(t.to(cfg["device"]) for t in batch)
            metrics = batch_step(model, batch, training)
            loss = metrics["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            ema.update()
            training.add(len(batch[0]), metrics)

        model.eval()
        with ema.applied():
            for seed in opt["validation_seeds"]:
                torch.manual_seed(seed)
                for batch in valid:
                    batch = tuple(t.to(cfg["device"]) for t in batch)
                    metrics = batch_step(model, batch, validation)
                    validation.add(len(batch[0]), metrics)

            train_stats, valid_stats = training.averages(), validation.averages()
            fields = training.rows(epoch, "train") + validation.rows(epoch, "valid")
            score = valid_stats[selection]
            if score < best:
                best, selected = score, epoch
                best_weights = [p.detach().to("cpu", copy=True) for p in model.parameters()]
            if score < patience_best - opt["min_delta"]:
                patience_best, stale = score, 0
            else:
                stale += 1

        seconds = perf_counter() - start
        row = dict(epoch=epoch, seconds=seconds, best_epoch=selected, stale_epochs=stale)
        row.update({"train_" + k: v for k, v in train_stats.items()})
        row.update({"valid_" + k: v for k, v in valid_stats.items()})
        append_rows(directory / "history.csv", [row])
        append_rows(directory / "fields.csv", fields)
        log.info("Epoch %d/%d  %s  train %.6f  valid %.6f  best %d  stale %d/%d  %.1fs",
                 epoch, opt["epochs"], selection, train_stats[selection], score, selected,
                 stale, opt["patience"], seconds)
        save_progress(directory, epoch=epoch, selected=selected, best=best, best_weights=best_weights,
                      patience_best=patience_best, stale=stale, model=model.state_dict(),
                      optimizer=optimizer.state_dict(), step=ema.step, ema=ema.shadow)

    # Buffers (geometry, preprocessing and latent scaling) are fixed throughout training.
    model.eval()
    with torch.no_grad():
        for p, saved in zip(model.parameters(), best_weights):
            p.copy_(saved)
    model.save(directory / "selected.tmp")
    (directory / "selected.tmp").replace(directory / "model.pt")
    log.info("Selected epoch %d with validation %s %.7g", selected, selection, best)
    return dict(selected_epoch=selected, validation_metric=selection, validation_score=best,
                epochs_completed=epoch, early_stopped=stale >= opt["patience"])
