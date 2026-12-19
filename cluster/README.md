# Running on the cluster

**Never use coding agents (Claude Code, Copilot agents, etc.) on the cluster.
Agents on the TU Berlin cluster get the account permanently banned. Do not
install them there and do not point them at it from your laptop.**

## Training is one line

On the login node, in the repo folder:

```bash
sbatch cluster/train.sbatch model=small
```

That's it. SLURM waits for a free GPU, starts our container there and runs the
training. Everything after the script name is a normal config override, the
same as locally (`optimizer=muon`, `experiment.max_steps=5000`,
`evaluator=tabpfn_val`, ...).

MS2 runs (step checkpoints every 1000 steps for comparing variants) use the
same line: `sbatch cluster/train.sbatch experiment=ms2 experiment.seed=1 model.use_qassmax=false`.

- Log: `outputs/slurm/<jobid>.out`
- Results: `outputs/runs/<date>/<time>/`, holding `metrics.csv`, the
  `checkpoints/` folder and the config in `.hydra/`. Live curves are on W&B.
- Stop it: `scancel <jobid>`.

## Watch your job

`sbatch` prints the job id (`Submitted batch job 5312345`). If you missed it,
`ls -t outputs/slurm | head -1` shows the newest log.

```bash
squeue -u $USER                     # waiting (PD) or running (R)? shows the JOBID
tail -f outputs/slurm/<jobid>.out   # follow the log live (Ctrl-C stops watching, not the job)
```

In `squeue`, `ST` is the state: `PD` = waiting for a GPU (`REASON` says why),
`R` = running. Once the job is gone from the list it has finished, crashed or
been cancelled:

```bash
seff <jobid>                                         # finished OK? time and memory used
tail -n 50 outputs/slurm/<jobid>.out                 # the end of the log
ls $(ls -td outputs/runs/*/* | head -1)/checkpoints  # checkpoints of the newest run
```

**W&B link.** W&B prints it into the log when training starts:

```bash
grep -i "view run" outputs/slurm/<jobid>.out   # wandb: View run ... at https://wandb.ai/...
```

Or open your project on wandb.ai (`WANDB_PROJECT` in `.env`). If there is no
link, `grep -i wandb outputs/slurm/<jobid>.out` tells why: no `wandb` lines =
not training yet or `logger=none`; `offline`/`disabled` = `WANDB_MODE` was set
when you submitted; a login error = `.env` is missing or its key is wrong.

Default machine: `gpu-teaching-2h`, 2 hours, 1 GPU, 8 CPUs. To change it, put
`sbatch` flags **before** the script name:

```bash
sbatch --partition=gpu-teaching-9m --time=00:09:00 cluster/train.sbatch model=tiny   # 9-minute test
sbatch --partition=gpu-teaching-5h --time=05:00:00 cluster/train.sbatch model=small  # 5 hours
```

Only use the `gpu-teaching-*` partitions.

## Continue a run

A job stops at its time limit. Shortly before the limit it saves a checkpoint,
and `scancel` saves one too. To continue, run the same line again with the old
run folder added:

```bash
sbatch cluster/train.sbatch model=small experiment.resume=outputs/runs/<date>/<time>
```

`experiment.max_steps` is the total number of steps, so long training is just
this line repeated until the total is reached.

## Once, before the first run

1. Clone the repo on the cluster and create `.env` in it. It is git-ignored, so
   never commit it.
   ```bash
   git clone https://github.com/MegaByteTron/tabicl-reproduction.git
   cd tabicl-reproduction
   printf 'WANDB_API_KEY=<key>\nWANDB_ENTITY=<user or team>\nWANDB_PROJECT=<project>\n' > .env
   ```
2. Create the log folder. SLURM does not create it, and without it the job
   disappears without a log.
   ```bash
   mkdir -p outputs/slurm
   ```
3. Container image. It is built by GitHub when a tag is pushed from your
   laptop: `git tag v0.0.3 && git push --tags`. Wait for the Actions tab to turn
   green. You need a new tag whenever `pyproject.toml` or `uv.lock` change,
   and **now**, because Lightning was added.

## First time after a change: test on 9 minutes

1. Check that it starts:
   `sbatch --partition=gpu-teaching-9m --time=00:09:00 cluster/train.sbatch model=tiny experiment.max_steps=20`.
   The log should say `GPU available: True` and show no errors.
2. Check that it saves when it runs out of time:
   `sbatch --partition=gpu-teaching-9m --time=00:09:00 cluster/train.sbatch model=tiny experiment.max_steps=1000000`.
   After the job ends, `outputs/runs/<date>/<time>/checkpoints/on_exception.ckpt`
   must exist. Resume it (see above) and check that the steps continue.

---

## Details (only if you need them)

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
`python -m scripts.evaluate model=small checkpoint=outputs/runs/<date>/<time>`.
Use the same model as in training.

**More machine options:** `--constraint="80gb|40gb|h100|h200"` gets a big GPU.
`--cpus-per-task=16` gives faster data, because the tables are generated on
the CPU.

**Another image version:**
`IMAGE=oras://ghcr.io/megabytetron/tabicl-reproduction:<tag>-sif sbatch cluster/train.sbatch ...`

**If something goes wrong**

| Problem | Fix |
|---|---|
| Job gone, no log | `mkdir -p outputs/slurm` |
| `ModuleNotFoundError: configs` | Submit from the repo folder |
| Missing package | Push a new tag (see "Once") |
| W&B hangs / no internet | `WANDB_MODE=offline sbatch ...`, later `wandb sync <folder>` |
| No `on_exception.ckpt` after a time limit | Resume from `last.ckpt`, which is saved every 100 steps: `experiment.resume=<run folder>` picks it |

**What the script does:** `cluster/train.sbatch` runs
`srun apptainer exec --nv … python -m scripts.train <your overrides>` and asks
SLURM to send a stop signal 3 minutes before the limit. Lightning saves the
checkpoint when it gets that signal. Every line of the script is commented.
