# Running on the cluster

A practical guide for people who have never used SLURM. Everything below is typed
by you, on the cluster, by hand.

**Never use coding agents (Claude Code, Copilot agents, etc.) on the cluster.
Agents on the TU Berlin cluster get the account permanently banned. Do not
install them there and do not point them at it from your laptop.**

## The basics

- **SLURM** is the queue of the cluster. You do not run heavy code on the login
  node; you ask SLURM for a machine (a "job") and it starts your code when one is
  free. `sbatch <script>` submits a job.
- **Partitions** are queues with a fixed time limit. A job is **killed** when it
  reaches the limit of its partition. Shorter partitions start sooner.
- **Apptainer** runs our container image (Python, PyTorch, all dependencies).
  The image holds only the libraries. Our code is read from your `git clone`.
- **`cluster/train.sbatch`** is the one script that submits a training run. It asks
  SLURM for one GPU, starts the container and runs `python -m scripts.train` with
  the Hydra overrides you give it. Read it once; every line is commented.

Run locally first: see
[`training/README.md`](../src/tabicl_reproduction/training/README.md).

## Partitions

| Partition | Limit | Use for |
|---|---|---|
| `gpu-teaching-9m` | 9 min | tests |
| `gpu-teaching-2h` | 2 h | normal runs (the default of `train.sbatch`) |
| `gpu-teaching-5h` | 5 h | longer runs |

Students may only use the GPU-TEACHING partitions (2D, 2H, 5H, 7D, 9M); never
submit to the other gpu-* partitions. 2D and 7D are not used here on purpose:
queue times are long and a crash loses days.

There are no presets. You choose with `sbatch` flags in front of the script; they
override the defaults written in `train.sbatch`:

```bash
# 9 minutes, for tests
sbatch --partition=gpu-teaching-9m --time=00:09:00 cluster/train.sbatch model=tiny
# 5 hours
sbatch --partition=gpu-teaching-5h --time=05:00:00 cluster/train.sbatch model=small
# Only on big GPUs
sbatch --constraint="80gb|40gb|h100|h200" cluster/train.sbatch model=small
# More CPUs (the prior generation is CPU-bound; one prior worker per CPU)
sbatch --cpus-per-task=16 cluster/train.sbatch model=small
```

Pick the shortest partition that fits. Always try new code on `gpu-teaching-9m`
first. Long training is a **chain** of `2h` / `5h` jobs, see "Stopping and resuming".

## One-time setup

1. **Weights & Biases.** Create an account at wandb.ai, create a project, copy your
   API key.
2. **Clone the repo** into your home on the cluster and create `.env` in it:
   ```bash
   git clone https://github.com/MegaByteTron/tabicl-reproduction.git
   cd tabicl-reproduction
   cat > .env <<'EOF'
   WANDB_API_KEY=<your key>
   WANDB_ENTITY=<your wandb user or team>
   WANDB_PROJECT=<project name>
   EOF
   ```
   `.env` is git-ignored. Never commit it. `scripts/train.py` reads it from the
   folder you start in.
3. **Registry login.** Create a GitHub token at github.com/settings/tokens with
   `read:packages` and `write:packages`, then on the cluster:
   ```bash
   apptainer remote login --username <github user> docker://ghcr.io
   ```
   and paste the token as the password.
4. **Build the image** (on your laptop, in the repo): push a tag so GitHub
   Actions builds and publishes it.
   ```bash
   git tag v0.0.2 && git push --tags
   ```
   Wait until the workflow in the repo's Actions tab is green. Make the package
   visible to the cluster (repo page -> Packages -> `tabicl-reproduction` ->
   settings) or keep it private and use the login from step 3. **A new tag is
   needed now**, because `lightning`, `hydra-zen` and `wandb` were added to the
   dependencies; push a new tag whenever `pyproject.toml` / `uv.lock` change.
5. **Log folder.** SLURM does not create the folder for job logs, and a job
   with a missing log folder fails without any message. Once, in the repo:
   ```bash
   mkdir -p outputs/slurm
   ```

### Benchmark data

The OpenML datasets live in `/home/space/datasets/<dataset>`, readable by
everyone (the code runs the equivalent of `chmod -R a+rX` on each dataset it
downloads). Download them once before the first run with an evaluator, so jobs
don't spend their time limit downloading. Get a shell inside the container (on a
CPU node, no GPU needed):

```bash
srun --partition=cpu-2h --pty bash
apptainer run --writable-tmpfs -B /home/space/datasets oras://ghcr.io/megabytetron/tabicl-reproduction:latest-sif /bin/bash
cd tabicl-reproduction
python -c "
from tabicl_reproduction.data.loader import default_data_dir
from tabicl_reproduction.data.openml_tables import OpenMLDataset
from tabicl_reproduction.data.benchmarks import BENCHMARKS
d = OpenMLDataset(datasets=BENCHMARKS['tabpfn_val'], data_dir=default_data_dir())
print(d.data_dir, 'failures:', d.download_all())
"
```

The first start downloads the image and can take a few minutes. `-B` makes the
shared datasets folder visible in the container; apptainer only mounts your home
by default. Datasets already there are skipped. Leave with `exit` (twice).

## Starting a run

From the repo root on the login node (no container shell needed):

```bash
sbatch cluster/train.sbatch model=small
```

Everything after the script name is a Hydra override, the same as locally:

```bash
sbatch cluster/train.sbatch model=small optimizer=muon scheduler=warmup_cosine \
  experiment.max_steps=5000 evaluator=tabpfn_val
```

To use another image version (variables written in front of `sbatch` reach the job):

```bash
IMAGE=oras://ghcr.io/megabytetron/tabicl-reproduction:v0.0.2-sif sbatch cluster/train.sbatch model=small
```

Run it from the repo root: the container starts in the folder you submit from and
finds `configs/`, `scripts/` and `src/` there. `sbatch` prints `Submitted batch job
<jobid>`.

## Where the outputs go

- The run folder `outputs/runs/<date>/<time>/` (path in the log) holds
  `metrics.csv`, `checkpoints/{last,best,on_exception}.ckpt`, `.hydra/` (the
  config) and `eval_datasets.jsonl`. Live curves are on W&B.
- The SLURM log (everything the job prints) is `outputs/slurm/<jobid>.out`.

## Stopping and resuming

- **Time limit.** `train.sbatch` asks SLURM to send SIGTERM 3 minutes before the
  limit. Lightning catches it and writes `checkpoints/on_exception.ckpt`; the job
  then ends. At most the step in progress is lost.
- **`scancel <jobid>`** also sends SIGTERM, so a cancelled run is saved the same way.
- **Resume** with the same overrides plus the old run folder:
  ```bash
  sbatch cluster/train.sbatch model=small experiment.resume=outputs/runs/<date>/<time>
  ```
  The resume starts a new run folder and continues at the saved step. It picks the
  newer of `on_exception.ckpt` and `last.ckpt`. `experiment.max_steps` is the
  **total** number of steps, not "more steps": to continue a 1000-step run for
  1000 more, set `experiment.max_steps=2000`.
- A long training is a chain of such jobs: start, wait for the time limit, resume
  from its run folder, repeat. The log shows when a job was stopped.

## Test order

Do these in order; do not skip ahead.

1. **Import check** (about a minute):
   ```bash
   sbatch --partition=gpu-teaching-9m --time=00:09:00 cluster/train.sbatch \
     model=tiny experiment.max_steps=20
   ```
   In `outputs/slurm/<jobid>.out` check for `GPU available: True` (Lightning's
   header), `bf16-mixed` precision (on A100/H100/H200) and no import errors.
2. **Time-limit test**: a run that is too long for the 9 minutes, so SLURM stops it:
   ```bash
   sbatch --partition=gpu-teaching-9m --time=00:09:00 cluster/train.sbatch \
     model=tiny experiment.max_steps=1000000
   ```
   After the job has ended, `outputs/runs/<date>/<time>/checkpoints/on_exception.ckpt`
   must exist and the log must show the SIGTERM (a line like `Received SIGTERM`).
   Then resume (same 9-minute flags, a larger `max_steps` than the step it reached)
   with `experiment.resume=<that run folder>` and check that the first logged step
   continues where the first run stopped. If `on_exception.ckpt` is missing, the
   signal did not reach Python: tell your supervisor, do not start long runs.
3. **Real runs** on `gpu-teaching-2h` / `5h`, chained with `experiment.resume=`.

## Monitoring

```bash
squeue -u $USER          # your queued and running jobs
scancel <jobid>          # cancel one job; the run is saved first
                         # (scancel -u $USER cancels all)
seff <jobid>             # after it ends: CPU/memory use and exit state
tail -f outputs/slurm/<jobid>.out    # follow the log
```

## Evaluation

Score a run on the benchmark from the container shell (see "Benchmark data" for
how to get one), in the repo root:

```bash
python -m scripts.evaluate model=small checkpoint=outputs/runs/<date>/<time>
```

Use the model config of the run. It writes `eval.json` to its own folder. Scoring
with `tabicl_reproduction.score` is described in the top-level README.

## Troubleshooting

- **The job vanished and there is no log.** `outputs/slurm/` did not exist when you
  submitted. `mkdir -p outputs/slurm` and submit again.
- **`ModuleNotFoundError: configs` (or `scripts`).** You submitted from the wrong
  folder. `cd` to the repo root; the script runs `python -m scripts.train`.
- **A new dependency is missing.** The image only contains what was in
  `pyproject.toml` when the tag was built. Push a new tag, wait for the
  workflow, then run again (`IMAGE=oras://...:<tag>-sif sbatch ...` uses a specific
  version).
- **Job ends exactly at the limit** (`seff` shows `TIMEOUT`). Look for
  `on_exception.ckpt` and resume, or pick a longer partition. If there is none, the
  job was killed before it could save; `last.ckpt` is then the newest checkpoint
  (every 100 steps by default).
- **No internet on the node / W&B hangs.** Use offline mode:
  `WANDB_MODE=offline sbatch cluster/train.sbatch ...`, then upload later with
  `wandb sync <wandb run folder>` (the path is in the log).
- **Disk.** `/home` has a 500 GB quota on shared storage. Avoid creating many small
  files (delete old `outputs/` folders and extra checkpoints).
