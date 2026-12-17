"""Campaign setup, config snapshots, logging and safe reuse of completed stages."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import logging
from pathlib import Path
import sys

import torch
import yaml

from . import autoencoder, diffusion
from .config import load_config, settings

STAGES = (*diffusion.COMPONENTS, "diffusion")
log = logging.getLogger("monthly_diffusion.training")


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stage_id(cfg, stage):
    """Include channel order. Changing diffusion options can reuse completed AEs."""
    keys = ["data", "co2", "statics", "member", "train_times", "valid_times", "seed"]
    keys += (["diffusion_config"] if stage == "diffusion" else
             ["autoencoder_config", stage + "_preprocessor"])
    opt = sorted(settings(cfg, stage).items())
    payload = json.dumps([stage, opt, *(cfg[k] for k in keys)])
    return sha256(payload.encode()).hexdigest()


def source_info(cfg):
    """Detect replacement of large NetCDF inputs without hashing entire archives."""
    info = {}
    for key in ("data", "co2", "statics"):
        if cfg[key] is not None:
            stat = Path(cfg[key]).stat()
            info[key] = [stat.st_size, stat.st_mtime_ns]
    return info


def completed(cfg, root, stage, inputs=None):
    directory = root / stage
    marker = directory / "selection.json"
    if not marker.exists():
        raise FileNotFoundError(f"No completed {stage} training in {directory}")
    result = json.loads(marker.read_text())
    if (result["stage_id"] != stage_id(cfg, stage)
            or (inputs is not None and result["inputs"] != inputs)):
        raise ValueError(f"Different settings or inputs in {directory}. Use another output root.")
    for name, expected in result["sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Changed {stage} artifact {name}. Cannot reuse this run.")
    return result


@contextmanager
def stage_lock(directory):
    """Prevent concurrent jobs from appending to the same histories on Mac and Linux."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        if sys.platform != "win32":
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Training already active in {directory}") from exc
        yield


def run_stage(cfg, root, source, stage):
    directory = root / stage
    inputs = {}
    if stage == "diffusion":
        for name in diffusion.COMPONENTS:
            ae = completed(cfg, root, name)
            if "sources" in inputs and inputs["sources"] != ae["inputs"]["sources"]:
                raise ValueError("The selected autoencoders used different source files")
            inputs["sources"] = ae["inputs"]["sources"]
            inputs[name] = ae["sha256"]
        if cfg["diffusion"]["decoded_validation"] and inputs["sources"] != source_info(cfg):
            raise ValueError("Validation sources changed since autoencoder training")
    else:
        inputs["sources"] = source_info(cfg)
    with stage_lock(directory):
        if (directory / "selection.json").exists():
            completed(cfg, root, stage, inputs)
            print(f"Reusing completed {directory}", flush=True)
            return
        marker = directory / "request.json"
        request = dict(stage_id=stage_id(cfg, stage), inputs=inputs)
        if marker.exists():
            if json.loads(marker.read_text()) != request:
                raise ValueError(f"Different training request in {directory}. Use a new output root.")
        else:
            if any(p.name != ".lock" for p in directory.iterdir()):
                raise FileExistsError(f"Unrecognized run in {directory}. Use a new output root.")
            (directory / "training.yaml").write_text(source, encoding="utf-8")
            (directory / "resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            marker.write_text(json.dumps(request, indent=2) + "\n")
        train_stage(cfg, stage, directory, inputs)


def train_stage(cfg, stage, directory, inputs):
    log.setLevel(logging.INFO)
    log.propagate = False
    handlers = [logging.StreamHandler(sys.stdout)]
    if cfg["log_to_file"]:
        handlers.append(logging.FileHandler(directory / "train.log", encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S"))
        log.addHandler(handler)
    try:
        log.info("Training %s on %s in %s", stage, cfg["device"], directory)
        torch.manual_seed(cfg["seed"])
        opt = settings(cfg, stage)
        if stage == "diffusion":
            result = diffusion.train(cfg, opt, directory)
            files = ["model.pt"]
        else:
            result = autoencoder.train(stage, cfg, opt, directory)
            files = ["model.pt", "latents.pt"]
        result.update(stage=stage, stage_id=stage_id(cfg, stage), inputs=inputs,
                      sha256={name: digest(directory / name) for name in files},
                      torch_version=str(torch.__version__))
        # Publish the marker last. A partial run cannot feed the next stage.
        temp = directory / "selection.tmp"
        temp.write_text(json.dumps(result, indent=2) + "\n")
        temp.replace(directory / "selection.json")
        (directory / "latest.pt").unlink(missing_ok=True)
    except Exception:
        log.exception("Training failed in %s", directory)
        raise
    finally:
        for handler in handlers:
            log.removeHandler(handler)
            handler.close()


def main(argv=None, *, stage=None):
    parser = argparse.ArgumentParser(description="Train one Monthly Diffusion case.")
    if stage is None:
        parser.add_argument("stage", choices=(*STAGES, "all"))
    parser.add_argument("--config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--member")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--train-times", nargs=2, metavar=("START", "END"))
    parser.add_argument("--valid-times", nargs=2, metavar=("START", "END"))
    parser.add_argument("--data-root")
    parser.add_argument("--output-root")
    parser.add_argument("--device")
    parser.add_argument("--log-to-file", action=argparse.BooleanOptionalAction)
    args = vars(parser.parse_args(argv))
    stage = args.pop("stage", stage)
    cfg, root, source = load_config(args.pop("config"), **args)
    if cfg["threads"]:
        torch.set_num_threads(cfg["threads"])
    for name in STAGES if stage == "all" else (stage,):
        run_stage(cfg, root, source, name)


if __name__ == "__main__":
    main()
