# One-node Derecho training pilot

This pilot trains four of the [40 campaign cases](manifest.csv). Each process has one GPU and trains the atmosphere VAE, ocean VAE and coupled diffusion model in sequence. The default job stops after training. Once the fits finish, use [the separate experiment submission](EXPERIMENTS.md#derecho) to generate the two controls and the historical/SSP3-7.0 ensemble. Neither mode uses a job array or automatic resubmission.

| GPU slot | Member | Seed | Validation | Training |
| --- | --- | ---: | --- | --- |
| 0 | r1i1p1f1 | 20260716 | 1850–1857 | 1858–1898 |
| 1 | r1i1p1f1 | 20260716 | 1900–1907 | 1908–1948 |
| 2 | r1i1p1f1 | 20260716 | 1958–1965 | 1966–2006 |
| 3 | r1i1p1f1 | 20260716 | 2042–2049 | 2050–2090 |

The training settings match the serial campaign, including the 1,000-epoch ceiling, early stopping, EMA selection and train-only AR(1) calibration. Keep these results for the full campaign. If one of these cases is also running on your Mac, count it once.

## Before allocating a GPU

On a Derecho login node, run from the repository root. Activate the conda environment containing your CUDA PyTorch build and the [package dependencies](../pyproject.toml). The commands below use the previous campaign's environment name. Substitute yours if it differs. The submitter captures the active conda prefix for the batch job.

```bash
module load conda cuda
conda activate monthly-diffusion-campaign
python -m campaign.derecho plan
python -m campaign.derecho check
```

Both commands are local. The input check inspects field names, time coverage, coordinates, statics and the monthly CO₂ forcing. It defers CUDA operations to the compute node. Only the r1 member NetCDF and the shared CO₂ file are needed with the supplied settings.

- Default data root is `/glade/work/khall/MDv1/monthly-diffusion-data/data`. File names come from [training.yaml](../configs/training.yaml).
- Default output root is `/glade/work/khall/MDv1/monthly-diffusion-v1-verification`. It is separate from the older repository's campaign.
- Use `--data-root PATH` and `--output-root PATH` on each command to override the defaults. Keep them on a filesystem accessible to both login and compute nodes.

## Submit once

Replace `YOUR_GPU_PROJECT` with your GPU allocation code. You can also set `DERECHO_PROJECT` and omit the account flag.

```bash
python -m campaign.derecho submit --account YOUR_GPU_PROJECT
```

The command rechecks inputs, prepares four ordinary training YAMLs and takes a snapshot of the source and settings. It prints the attempt directory and job ID. Use the Python command for submission because the [PBS script](derecho.pbs) needs that snapshot and environment.

The request is one exclusive node in `main`, four GPUs, 64 CPU cores, 400 GB of host memory and a four-hour walltime. With [NCAR's economy factor of 0.7](https://ncar-hpc-docs.readthedocs.io/en/latest/pbs/charging/), a full four hours uses 16 raw GPU-hours and charges 11.2 GPU-hours. Earlier completion costs less. Each retry is a new allocation of the whole node even when fewer than four cases remain.

## Watch, debug and restart

```bash
python -m campaign.derecho status
qstat -f JOB_ID
```

Replace `JOB_ID` with the printed ID. In the attempt directory under `pilot/`, watch the four worker logs with `tail -f gpu*.log`. The launcher samples GPU utilization and memory every 30 seconds into `gpu.csv` when `nvidia-smi` is available. `pbs.log` contains the scheduler output and may only appear after PBS stages it back. `pilot.json` records the environment, source file identities, case names and config hashes. The selected weights, histories and checkpoints live in the [standard case directories](README.md#artifacts) outside the attempt snapshot.

If a worker fails, the supervisor stops the others and reports the failing log. To stop the allocation manually, use `qdel JOB_ID`. After the job ends, rerun the same submission command to continue from committed epochs. The launcher rejects a duplicate active job and skips completed fits after checking their artifacts. When all four are complete, it exits without calling `qsub`.

On the node, one supervisor holds the campaign lock. Each worker gets its own `CUDA_VISIBLE_DEVICES` value and must see exactly one working CUDA device. It then takes independent stage locks. The workers never invoke four competing copies of the serial campaign runner.
