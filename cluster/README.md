# Running on the cluster

**Never use coding agents (Claude Code, Copilot agents, etc.) on the cluster.
Agents on the TU Berlin cluster get the account permanently banned. Do not
install them there and do not point them at it from your laptop.**

Everything below is typed by hand on the login node (`hydra`), in the repo folder.

## 1. Setup (once)

```bash
git clone https://github.com/MegaByteTron/tabicl-reproduction.git
cd tabicl-reproduction
printf 'WANDB_API_KEY=<key>\nWANDB_ENTITY=<user or team>\nWANDB_PROJECT=<project>\n' > .env
mkdir -p outputs/slurm    # SLURM does not create the log folder; without it the job vanishes
```

`.env` is git-ignored; never commit it. Before a run, `git pull` to get the
newest code.

The container image (Python and all packages) is built by GitHub when a tag is
pushed from your laptop: `git tag v0.0.<n> && git push --tags`, then wait until
the Actions tab is green. Only needed when `pyproject.toml` or `uv.lock` change.

## 2. Start a training run

```bash
sbatch cluster/train.sbatch model=small
```

SLURM waits for a free GPU, starts our container there and trains. You choose
two kinds of settings:

**Training settings** come **after** the script name (the same as locally):

```bash
sbatch cluster/train.sbatch model=small optimizer=muon experiment.max_steps=5000
sbatch cluster/train.sbatch experiment=ms2 experiment.seed=1 model.use_qassmax=false \
  experiment.name=no_qassmax_seed1                      # an MS2 run
```

| Setting | Examples |
|---|---|
| `model=` | `tiny`, `small`, `paper` |
| `optimizer=` / `scheduler=` | `adamw_sf`, `adamw`, `muon` / `constant`, `warmup_cosine` |
| `experiment=` | `ms2` (10k steps, weights every 1k steps) |
| `experiment.<field>=` | `seed`, `max_steps`, `name` (the W&B run name) |
| `model.<switch>=false` | `use_qassmax`, `use_target_aware_embedding` |
| `evaluator=` | `tabpfn_val` (benchmark every 100 steps) |

All options: [`training/README.md`](../src/tabicl_reproduction/training/README.md).

**Cluster settings** (which machine, how long) come **before** the script name.
Default: `gpu-teaching-2h`, 2 hours, 1 GPU, 8 CPUs.

```bash
sbatch --partition=gpu-teaching-9m --time=00:09:00 cluster/train.sbatch model=tiny   # 9-minute test
sbatch --partition=gpu-teaching-5h --time=05:00:00 cluster/train.sbatch model=small  # 5 hours
```

Only use the `gpu-teaching-*` partitions. `--cpus-per-task=16` makes the data
faster (tables are generated on the CPU); `--constraint="80gb|40gb|h100|h200"`
asks for a big GPU.

## 3. Continue a run

A job is stopped at its time limit. 3 minutes before, it saves a checkpoint
(`scancel` saves one too). To continue, run the same line again plus the run folder:

```bash
sbatch cluster/train.sbatch model=small experiment.resume=outputs/runs/<date>/<time>
```

`experiment.max_steps` is the total, so long training is this line repeated
until the total is reached.

## 4. Watch your job

`sbatch` prints the job id (`Submitted batch job 5312345`); the newest log is
`ls -t outputs/slurm | head -1`.

```bash
squeue -u $USER                     # PD = waiting for a GPU, R = running; gone = ended
tail -f outputs/slurm/<jobid>.out   # follow the log (Ctrl-C stops watching, not the job)
scancel <jobid>                     # stop it (saves a checkpoint first)
```

After it ended:

```bash
sacct -j <jobid> --format=JobID,Start,Elapsed,State   # how long, finished OK?
tail -n 50 outputs/slurm/<jobid>.out                  # end of the log
ls $(ls -td outputs/runs/*/* | head -1)/checkpoints   # checkpoints of the newest run
```

Results are in `outputs/runs/<date>/<time>/`: `metrics.csv`, `checkpoints/`
and the config in `.hydra/`.

**W&B (live curves).** The link is in the log once training starts:
`grep -i "view run" outputs/slurm/<jobid>.out`, or open your project on
wandb.ai. No link? `grep -i wandb outputs/slurm/<jobid>.out`: no lines = not
training yet; `offline`/`disabled` = `WANDB_MODE` was set; a login error = `.env`
is missing or its key is wrong. What each metric means: training README.

## 5. After a code change: test on 9 minutes

1. It starts: `sbatch --partition=gpu-teaching-9m --time=00:09:00 cluster/train.sbatch model=tiny experiment.max_steps=20`.
   The log says `GPU available: True` and shows no errors.
2. It saves at the time limit: the same with `experiment.max_steps=1000000`.
   The job ends after about 6 minutes, and the run folder has
   `checkpoints/on_exception.ckpt`. Continue it (section 3) and check that the
   steps go on instead of starting at 0.

---

## Details

**Benchmark data** for `evaluator=tabpfn_val` is downloaded once to
`/home/space/datasets`, from a shell inside the container:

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

**Evaluate** a finished run from the same container shell:
`python -m scripts.evaluate model=small checkpoint=outputs/runs/<date>/<time>`
(same model as in training).

**Benchmark the batching** (`data.group_size` tables per forward pass times
`experiment.accum_steps` passes per update; every pair below is 8 tables per
update). Type the loop by hand, then compare the four runs from the container
shell, with their run folders (set `experiment.name` to tell them apart in W&B):

```bash
for G_A in "1 8" "2 4" "4 2" "8 1"; do set -- $G_A
  sbatch --partition=gpu-teaching-9m --time=00:09:00 cluster/train.sbatch model=small \
    data.group_size=$1 experiment.accum_steps=$2 experiment.max_steps=300 experiment.name=bench_g$1_a$2
done
# in the container shell, after the jobs finished:
python -m scripts.compare_runs outputs/runs/<date>/<time> ...
```

It prints, per run, the median `speed/tables_per_sec`, the peak GPU memory and the
median `time/data` and `time/compute` (the first window is skipped). Pick the pair
with the highest `tables_per_sec` that fits in memory.

**Another image version:**
`IMAGE=oras://ghcr.io/megabytetron/tabicl-reproduction:<tag>-sif sbatch cluster/train.sbatch ...`

**If something goes wrong**

| Problem | Fix |
|---|---|
| Job gone, no log | `mkdir -p outputs/slurm` |
| `ModuleNotFoundError: configs` | Submit from the repo folder |
| Missing package | Push a new image tag (section 1) |
| W&B hangs / no internet | `WANDB_MODE=offline sbatch ...`, later `wandb sync <folder>` |
| No `on_exception.ckpt` after a time limit | `experiment.resume=<run folder>` uses `last.ckpt` (saved every 100 steps) |

**What the script does:** `cluster/train.sbatch` runs
`srun apptainer exec --nv … python -m scripts.train <your settings>` and asks
SLURM to send a stop signal 3 minutes before the limit; Lightning saves the
checkpoint when it gets it. Every line of the script is commented.
