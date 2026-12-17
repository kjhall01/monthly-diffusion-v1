#!/usr/bin/env bash
# Each argument is a complete training YAML. Fail before using an unfinished stage.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if (( $# == 0 )); then
    set -- "$here/../configs/training.yaml"
fi
for config in "$@"; do
    python "$here/train_atmos_autoencoder.py" --config "$config"
    python "$here/train_ocean_autoencoder.py" --config "$config"
    python "$here/train_diffusion.py" --config "$config"
done
