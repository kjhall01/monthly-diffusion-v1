# Five-member climate experiments

Run these after training. The pilot uses five stochastic realizations per ensemble, or 25 trajectories for each selected fit. It reuses the existing atmosphere, ocean and diffusion checkpoints. The original training and [two-start forecast](README.md#held-out-forecasts) commands remain available.

| Experiment | Observed January and February | CO₂ during generation | Predicted months | Ensembles |
| --- | --- | --- | ---: | --- |
| `piControl` | 1850 | 1850 annual mean | 6,000 | A and B |
| `pdControl` | 2014 | 2014 annual mean | 6,000 | A and B |
| `historical-ssp370` | 1850 | Monthly historical through 2014, then SSP3-7.0 through December 2100 | 3,010 | B |

**A measures spread growth.** All five rows start from r6. Each has an independent noise stream. **B measures spread retention.** Each of r6 through r10 supplies one initial state and gets its own stream. The controls batch A and B in that order. The transient uses B alone. Within a fit, the preindustrial B runs and the transient runs share both encoded histories and noise sequences. These paired draws help compare distributions and forced changes. Individual climates can diverge.

The model uses the observed monthly CO₂ to encode January and February. Each control then holds CO₂ at the arithmetic mean of the twelve monthly values in its start year, read from the configured forcing file. The seasonal cycle continues. The first predicted month is March. The controls run through February 2350 and February 2514 on synthetic calendars. Retain the early adjustment for spread diagnostics and check drift before estimating stationary variability.

## Required inputs

- Completed fits with the original training configuration, selection records and shared monthly CO₂ file. Use the same data and output roots as for training.
- Held-out E3SMv2 files for r6i1p1f1 through r10i1p1f1. Only January and February of 1850 and 2014 are needed from the physical fields. Each selected experiment checks just its required dates.
- The default [training template](../configs/training.yaml) points into a directory named for the five training members. If the held-out files are elsewhere, append the following option to the check, run, submit and status commands, replacing the example directory. Quote the template and retain `{member}`.

```bash
--eval-data '/path/to/heldout/e3smv2_monthly_1deg_{member}_185001-210012.nc'
```

## Derecho

Use the same activated CUDA environment and paths as the [one-node training pilot](DERECHO.md). From the repository root, preview and validate the four completed fits before spending GPU time.

```bash
python -m campaign.derecho plan --experiments
python -m campaign.derecho check --experiments
python -m campaign.derecho submit --experiments --account YOUR_GPU_PROJECT
python -m campaign.derecho status --experiments
```

The `--experiments` flag selects evaluation. Omitting it selects training. The submitter requests one four-GPU node with the existing four-hour limit. Each GPU advances one fit through its experiments in sequence. All four fits together produce 100 trajectories. The worker logs are under `pilot/<attempt>/`. Rerun the same submission after the previous job exits if more time is needed. The submitter checks the archive hashes, skips completed fits and makes no submission when all outputs verify. There is no automatic resubmission.

For a short end-to-end test, append `--experiment piControl --control-years 1` to each command. This still requests the full node. A short control has a separate output directory.

## Serial execution on Mac or CPU

By default the serial command selects the 1966–2006 r1 fit with seed 20260716. Run it from the repository root after installing the package dependencies.

```bash
python -m campaign.experiments plan
python -m campaign.experiments check
python -m campaign.experiments run
python -m campaign.experiments status
```

Use `--case CASE_ID` repeatedly for specific [manifest](manifest.csv) entries, or `--all-fits` for all 40. The serial route accepts `--config`, `--device`, `--output-root` and `--data-root`. The output root is the verification directory containing the trained fits.

## Scaling and outputs

Both routes accept `--members 16` to use r6–r21, `--control-years N` to change the length of both controls and repeated `--experiment NAME` to select experiments. The transient always ends in December 2100. The full ensemble starts a separate archive and reuses the first five seed assignments. It recomputes those rows as part of the larger batch.

Under each fit, the defaults write to `experiments/piControl/n05-500y/`, `experiments/pdControl/n05-500y/` and `experiments/historical-ssp370/n05/`. They leave training outputs and the original `rollouts/` untouched.

- `index.json` records model hashes, input identities, forcing, sampler and the ordered trajectory table. Each row identifies the ensemble, realization, physical source member and noise seed. The `noise_member` is the member ID used to derive the seed, which can differ from the physical source in A.
- `initial.pt` holds the two encoded observations. Each `chunk-*.pt` contains up to twelve generated months, dates, ppm, normalized atmosphere and ocean latents in [time, trajectory, node, channel] order, component noise and CPU random-generator states. The runner checkpoints after each chunk.
- `verified.json` is written after the last chunk decodes successfully for every trajectory with the expected finite-value masks. Decoded fields are discarded. For later analysis, use the saved dates and ppm with the selected models and the [decode helper](../monthly_diffusion/rollout.py). There is no automatic spinup exclusion.

For example, inspect a single B realization from the first control chunk.

```python
import json
from pathlib import Path
import torch

archive = Path("experiments/piControl/n05-500y")  # relative to the fit directory
rows = json.loads((archive / "index.json").read_text())["identity"]["trajectories"]
i = next(i for i, row in enumerate(rows) if row["ensemble"] == "B" and row["realization"] == 1)
chunk = torch.load(archive / "chunk-00000.pt", map_location="cpu", weights_only=True)
print(rows[i], chunk["dates"], chunk["ppm"], chunk["ocean"][:, i].shape)
```
