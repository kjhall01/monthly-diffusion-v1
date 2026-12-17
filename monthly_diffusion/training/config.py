"""One case per member, pair of periods and random initialization."""

import math
from pathlib import Path
import re

import torch
import yaml

from ..preprocessing import _ConfigLoader
from .data import month_id


OPTIMIZER = {"epochs", "batch_size", "patience", "min_delta", "learning_rate",
             "weight_decay", "eps", "ema_decay"}
STAGES = {
    "autoencoder": {"beta", "validation_seeds"},
    "diffusion": {"rollout_steps", "loss_weight", "validation_seeds", "decoded_validation"},
}


def check_keys(mapping, required, optional=()):
    if not isinstance(mapping, dict):
        raise ValueError("Expected a YAML mapping")
    missing = set(required) - mapping.keys()
    extra = mapping.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"Missing keys {sorted(missing)}, unknown keys {sorted(extra)}")


def settings(cfg, stage):
    key = "diffusion" if stage == "diffusion" else "autoencoder"
    return {k: cfg[k] for k in OPTIMIZER} | cfg[key]


def validate(cfg):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", cfg["member"]):
        raise ValueError("Supply a member ID, e.g. r1i1p1f1")
    if cfg["threads"] is not None and (type(cfg["threads"]) is not int or cfg["threads"] < 1):
        raise ValueError("threads must be positive or null")
    for stage, keys in STAGES.items():
        check_keys(cfg[stage], keys, OPTIMIZER)
        opt = settings(cfg, stage)
        for name in ("epochs", "batch_size", "patience", "rollout_steps"):
            if name in opt and (type(opt[name]) is not int or opt[name] < 1):
                raise ValueError(f"{name} must be a positive integer")
        seeds = opt["validation_seeds"]
        if not isinstance(seeds, list) or not seeds or any(
            type(s) is not int or not 0 <= s < 2**63 for s in [cfg["seed"], *seeds]
        ):
            raise ValueError("Provide nonnegative integer seeds and at least one validation seed")
        for name, value in opt.items():
            if name not in ("validation_seeds", "decoded_validation"):
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f"Supply a finite number for {name}")
        if not 0 <= opt["ema_decay"] < 1:
            raise ValueError("ema_decay must be in [0, 1)")
        for key in ("min_delta", "weight_decay", "beta"):
            if key in opt and not opt[key] >= 0:
                raise ValueError(f"{key} must be nonnegative")
        for key in ("learning_rate", "eps", "loss_weight"):
            if key in opt and not opt[key] > 0:
                raise ValueError(f"{key} must be positive")
    if type(cfg["log_to_file"]) is not bool or type(cfg["diffusion"]["decoded_validation"]) is not bool:
        raise ValueError("Use true or false for logging and decoded validation")
    for key in ("train_times", "valid_times"):
        start, end = map(month_id, cfg[key])
        if end < start:
            raise ValueError(f"Reversed {key}")
        cfg[key] = [str(v)[:7] for v in cfg[key]]
    train, valid = cfg["train_times"], cfg["valid_times"]
    if max(train[0], valid[0]) <= min(train[1], valid[1]):
        raise ValueError("Training and validation months overlap")


def load_config(path, **overrides):
    path = Path(path).expanduser().resolve()
    source = path.read_text(encoding="utf-8")
    cfg = yaml.load(source, Loader=_ConfigLoader)
    required = {"data_root", "data", "co2", "statics", "member", "train_times", "valid_times",
                "seed", "output_root", "log_to_file", "device", "threads", "autoencoder_config",
                "diffusion_config", "atmosphere_preprocessor", "ocean_preprocessor"}
    check_keys(cfg, required | OPTIMIZER | STAGES.keys())
    if (overrides.get("member") not in (None, cfg["member"]) and "{member}" not in cfg["data"]):
        raise ValueError("Use {member} in the data path before overriding the member")
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    validate(cfg)

    def resolve(name, base=path.parent):
        return (base / Path(name).expanduser()).resolve()

    for key in ("data_root", "output_root"):
        cfg[key] = str(resolve(cfg[key]))
    for key in ("data", "co2", "statics"):
        if cfg[key] is not None:
            name = cfg[key].format(member=cfg["member"])
            cfg[key] = str(resolve(name, Path(cfg["data_root"])))
    for key in ("autoencoder_config", "diffusion_config", "atmosphere_preprocessor", "ocean_preprocessor"):
        if not isinstance(cfg[key], dict):
            cfg[key] = yaml.load(resolve(cfg[key]).read_text(encoding="utf-8"), Loader=_ConfigLoader)
    if cfg["device"] == "auto":
        cfg["device"] = ("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    periods = "_".join("-".join(cfg[k]) for k in ("train_times", "valid_times"))
    root = Path(cfg["output_root"]) / cfg["member"] / periods / f"seed-{cfg['seed']}"
    return cfg, root, source
