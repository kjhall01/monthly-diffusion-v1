# Serial verification campaign on a Mac mini

For one four-GPU node, see the [Derecho training pilot](DERECHO.md).

Run from the repository root in the Python environment you use for Monthly Diffusion. The [40-case manifest](manifest.csv) is copied unchanged from the [Derecho campaign](https://github.com/kjhall01/monthly-diffusion/tree/2b1522f0ca393d1581260c020234a2a78f643802/campaign). The runner uses the v1 training code. Numerical results can differ between implementations and devices.

## Start training

Check `data_root`, `data` and `co2` in [configs/training.yaml](../configs/training.yaml). The default data root is `~/Dev/monthly-diffusion-data/data`. The member file must contain one member with all fields and the two statics, unless `statics` points to a separate file. Supply the same monthly historical / SSP3-7.0 CO₂ forcing for every fit.

```bash
python -m pip install -e .
python campaign/run.py plan
python campaign/run.py check
caffeinate -i python campaign/run.py train
```

- `plan` prints IDs, dates, device and paths without loading data or making directories.
- `check` checks the selected training files, coordinates, monthly coverage, variables, CO₂ and a device allocation. It only needs r1–r5 for the full training queue.
- `prepare` writes the plan without running any jobs. Training also prepares it automatically.
- `train` runs atmosphere → ocean → diffusion, then moves to the next fit in manifest order. Each stage runs in a fresh process. There is one active job at a time. The queue stops on failure. Rerun the same command to reuse verified fits and continue from the last complete training epoch.
- `status` checks selected model and cache hashes and reports training progress and the number of rollout receipts. You can run it in a second terminal.

For a first fit using the familiar 1966–2006 training interval, run the following instead of starting the full queue immediately. This fit counts toward the 40.

```bash
caffeinate -i python campaign/run.py train --case reanalysis_matched_r1_s20260716
python campaign/run.py status
```

Repeat `--case` to select several IDs. The default device is automatic, using MPS on a supported Apple Silicon Mac. Use `--device cpu` to choose CPU explicitly. Set `--output-root /Volumes/YourDisk/verification` to change the campaign folder. Use the same options on all commands for a given queue. The `--config` option accepts another training template. Keep the checkout, environment, template and input files stable while the queue is running. Keep the terminal session open. `caffeinate -i` prevents idle sleep while the command runs.

## Design

Each row uses **five independent single-member fits** (r1i1p1f1 through r5i1p1f1), each repeated with end-to-end training seeds `20260716` and `20260717`. The full design is 4 × 5 × 2 = 40 fits, or 120 selected models.

| Era | Validation | Training | Within-member test |
| --- | --- | --- | --- |
| Early historical | 1850–1857 | 1858–1898 | 1899–1906 |
| Early 20th century | 1900–1907 | 1908–1948 | 1949–1956 |
| Reanalysis-matched | 1958–1965 | 1966–2006 | 2007–2014 |
| Late SSP3-7.0 | 2042–2049 | 2050–2090 | 2091–2098 |

All intervals run from January of the first year to December of the last. Each fit has 492 training months and 96 validation months. The 96 test months are reserved in the manifest. They never enter the training configuration, preprocessing, early stopping or AR(1) calibration. Computing test-set skill and plotting trajectories are separate analyses.

The runner takes the member, dates and seed from the manifest and uses the campaign cap of 1,000 epochs for all three stages. The shipped template uses patience 5, β = 0.01, EMA selection, train-only latent normalization, separate calibrated atmosphere and ocean AR(1) timescales, and a three-month diffusion objective with seven denoising evaluations. See the [training guide](../README.md#train-one-case) for histories, metrics and restart behavior.

## Climate experiments

Use the [five-member experiment guide](EXPERIMENTS.md) for the two fixed-CO₂ controls and the historical/SSP3-7.0 ensemble. The commands below implement the original two-start forecast design.

## Held-out forecasts

Run these separately when r6–r21 and the selected models are available. You can use the same `--case` option for one completed fit. With no case filter, `rollout` checks all 40 fits before generation.

```bash
python campaign/run.py check-rollout
caffeinate -i python campaign/run.py rollout
```

If the held-out files live elsewhere, pass the same quoted path template to both commands, for example `--eval-data '/Volumes/E3SM/e3smv2_monthly_1deg_{member}_185001-210012.nc'`. The check reads coordinates and metadata and requires only January and February of each initialization year in the held-out fields. Future forcing comes from the prescribed CO₂ file.

| Observed initial states | First forecast | Last forecast | Months | Trajectories per fit |
| --- | --- | --- | ---: | ---: |
| January–February 1850 | March 1850 | December 2100 | 3,010 | 32 |
| January–February 2050 | March 2050 | December 2100 | 610 | 32 |

Each fit and start year runs in turn. Within one start, the model advances 32 trajectories together in a tensor batch. The two base seeds `20261123` and `20261124` are each hashed with every held-out member ID using the original SHA-256 mapping. Each trajectory has a dedicated CPU random generator. The 32 streams are paired across fits and start years. Both components maintain their own AR(1) terminal noise. Initialization uses the selected encoders' normalized posterior means. Later states come entirely from the coupled transition with the 31-point evaluation sampler.

The 2,560 trajectories contain 4,633,600 predicted member-months. For the default 162 nodes and four channels per component, float32 latents alone total about 24 GB. Allow additional room for noise, random states, model checkpoints, caches and logs.

## Artifacts

Under the default `runs/verification/`, `plan/` contains the manifest, shared settings, resolved case YAMLs and the evaluation seed map. Individual fits use the existing `<member>/<train-range>_<valid-range>/seed-<seed>/` layout. The three stage directories contain selected models, `history.csv`, `fields.csv`, logs and training metadata. A changed configuration requires a separate output root.

Each fit's `rollouts/from_1850/` and `rollouts/from_2050/` contain the following files.

- `index.json` records the model and CO₂ hashes, source file identities, trajectory order, device, software version, timesteps and SHA-256 of each data file.
- `initial.pt` contains the two observed months encoded in diffusion space. Each `chunk-*.pt` stores 12 forecast months, with 10 in the final chunk. Read with `torch.load(path, map_location="cpu", weights_only=True)`. The `atmosphere` and `ocean` arrays have dimensions `[time, trajectory, node, channel]`. Use `dates`, `ppm` and the ordered `identity.trajectories` list in the index to identify each value.
- Rerunning `rollout` checks archive hashes and resumes from the last committed chunk using its last two latent states, component noise and all 32 random states. Each start gets a `verified.json` receipt after decoding the final chunk for every trajectory and checking finite physical values against fitted masks. Full physical fields are discarded after the check.
