# Training

One run is one Hydra-Zen config. Lightning does the training. Run from the repo
root on your laptop: no SLURM, W&B is off unless you ask for it.

```bash
# Smoke test (seconds): tiny model on the CPU, no benchmark evaluation (the default)
uv run python -m scripts.train model=tiny experiment.max_steps=10 trainer.accelerator=cpu

# A real local run: small model, evaluation on tabpfn_val every 100 steps
uv run python -m scripts.train model=small evaluator=tabpfn_val experiment.max_steps=1000

# Other choices
uv run python -m scripts.train model=small optimizer=muon scheduler=warmup_cosine

# Change single values, or any other Lightning Trainer argument with a leading +
uv run python -m scripts.train optimizer.lr=5e-4 experiment.accum_steps=4 \
  +trainer.log_every_n_steps=5

# Continue a run from its folder (same overrides as before; max_steps is the total)
uv run python -m scripts.train model=tiny experiment.max_steps=20 \
  trainer.accelerator=cpu experiment.resume=<run dir>
```

On the cluster use `sbatch cluster/train.sbatch <same overrides>` instead, see
[`cluster/README.md`](../../../cluster/README.md).

## Config groups

Pick one option per group with `group=name`; change a value with `group.key=value`.

| Group | Options (default first) | What it is |
|---|---|---|
| `model` | `small`, `paper`, `tiny` | Size of NanoTabICLv2 (`tiny` only for smoke tests) |
| `optimizer` | `adamw_sf`, `adamw`, `muon` | Schedule-free AdamW, AdamW, Muon + AdamW |
| `scheduler` | `constant`, `warmup_cosine` | Learning-rate schedule |
| `data` | `prior` | Synthetic tables from the prior (workers = `SLURM_CPUS_PER_TASK`, else 0); `data.group_size` (4) tables per forward pass |
| `evaluator` | `none`, `tabpfn_val` | Benchmark evaluation every `eval_every_n_steps` |
| `trainer` | `default` | Lightning `Trainer` (accelerator, devices, precision `auto` = bf16 if the GPU can) |
| `logger` | `wandb`, `none` | W&B on top of the CSV log; only active with `WANDB_MODE=online` (or `offline`) |
| `experiment` | `default` | The run settings below |

`experiment` fields (default): `name` (run), `seed` (0), `max_steps` (1000, the
total number of optimizer steps), `accum_steps` (2, forward passes per step), `clip_norm` (1.0),
`max_bad_steps` (10), `eval_every_n_steps` (100), `log_every_n_steps` (10),
`checkpoint_every_n_steps` (100), `resume` (none), `run_dir` (Hydra's output folder).

## The run folder

`outputs/runs/<date>/<time>/` (printed at the start) contains:

- `metrics.csv`: all logged metrics (read it with `pandas.read_csv`)
- `checkpoints/last.ckpt` (periodic), `step_<N>.ckpt` (every `experiment.save_every`
  steps, off by default; for comparing variants at the same steps), `best.ckpt` (best `eval/log_loss`, only with
  an evaluator), `on_exception.ckpt` (SIGTERM, Ctrl-C or crash)
- `eval_datasets.jsonl`: per-dataset scores at every evaluation
- `.hydra/`: the config of the run; `hparams.yaml`: the resolved config

## What is logged (metrics.csv and W&B)

The same metrics go to `metrics.csv` and, when it is on, to W&B. Give runs a
name you can find again, e.g. `experiment.name=no_qassmax_seed1` (the default
is just `run`). W&B also shows the command, the git commit, the GPU and the
full config of every run.

| Metric | Meaning |
|---|---|
| `train/loss`, `train/accuracy` | Mean over the forward passes (groups) since the last log line (every `log_every_n_steps`) |
| `train/lr` | Learning rate; with `adamw_sf` it rises linearly during its 200 warmup steps |
| `train/grad_norm` | Gradient norm before clipping |
| `train/skipped_steps`, `train/nonfinite_losses` | Updates skipped (NaN/inf gradient) and forward passes with a NaN/inf loss; should stay 0 |
| `prior/n_rows`, `prior/n_features`, `prior/n_classes` | Average size of the generated tables |
| `time/data`, `time/compute` | Seconds spent waiting for tables vs. training on them; if `data` is larger, the CPUs are the bottleneck (more `--cpus-per-task`) |
| `speed/tables_per_sec`, `time/train_total`, `progress/tables_seen` | Throughput, total training time, tables seen |
| `gpu/mem_peak_gb` | Peak GPU memory since the last log line |
| `epoch/loss`, `epoch/accuracy` | Mean over one evaluation interval (`eval_every_n_steps`) |
| `eval/*` | Mean benchmark scores (only with `evaluator=tabpfn_val`) |

**Quick check of a finished run** (e.g. in the W&B run's Overview → Summary):
state "Finished", `trainer/global_step` = `max_steps - 1` (W&B counts from 0),
`train/loss` falling and not NaN, `train/skipped_steps` 0, `time/data` and
`time/compute` above 0, and the command and git commit you expected.

## Resume

A new run refuses to start in a folder that already has checkpoints. The seed is
stored in every checkpoint, and a resume with another `experiment.seed` is refused.

`experiment.resume=<run dir>` starts a **new** run folder and continues from the
newer of `on_exception.ckpt` and `last.ckpt` of the old one (a `.ckpt` file also
works). Keep the other overrides the same; `experiment.max_steps` is the total, so
to train 500 more steps after 1000, set `experiment.max_steps=1500`.

## Evaluation

Score saved weights on the benchmark without training. Use the model config of the
run; `weights=best` (default), `weights=last` or `weights=step_1000` (a step
checkpoint, see `experiment.save_every`):

```bash
uv run python -m scripts.evaluate model=small checkpoint=<run dir>
```

It writes `eval.json` (summary and one row per dataset) to its own run folder.
Old run folders (`best.pt`, `model.pt`) still load.

`experiment=ms2` is the MS2 protocol: 10k steps, `step_<N>.ckpt` every 1000 steps, no
evaluator, so no checkpoint is chosen on tabpfn_val. `score`, `needle_eval` and
`train_apply` (see the top-level README) read these runs, and runs from before the
Lightning refactor, through `run_info()` in `training/evaluate.py`.

## How it fits together

- `configs/` (Hydra-Zen) describes a run; `configs/store.py` registers the options.
- `scripts/train.py` loads `.env`, composes the config and calls `train()`.
- `training/train.py` `train()` builds the `TabICLModule` (`module.py`), the
  callbacks (`callbacks.py`) and the loggers, and runs Lightning's `fit`.
- On SLURM, `cluster/train.sbatch` runs the same command in the container.

## Behavior notes

- `data.group_size` is the number of same-shape tables in one forward pass (as in
  the official TabICLv2 stage 1): rows, train/test split and number of features are
  drawn once per group, while the categorical structure, number of classes and
  column order are per table. `group_size=1` gives single tables.
- `accum_steps` is the number of forward passes (groups) per optimizer step, i.e.
  Lightning's `accumulate_grad_batches`. An update sees
  `tables per update = group_size * accum_steps` tables (default 4 * 2 = 8); `train()`
  records it as `tables_per_update` in the logged config. One Lightning "epoch" is
  one `eval_every_n_steps` interval.
- The loss of a group is the mean over all its labelled test rows. This equals the
  average of the per-table losses when every table has the same number of labelled
  rows; otherwise tables with more labelled rows weigh more. A group without a
  labelled test row is skipped, and `progress/tables_seen` counts tables.
- To pick `group_size` and `accum_steps` for a fixed number of tables per update, run
  each pair for a few hundred steps and compare them:
  `python -m scripts.compare_runs <run dir> ...` (see `cluster/README.md`).
- A step with a non-finite gradient (or only non-finite losses) is skipped, but it
  still counts as a step; `max_bad_steps` skips in a row abort the run.
- With schedule-free optimizers the evaluated weights are the averaged ones; they
  are stored as `eval_state_dict` in each checkpoint and used by evaluation.
- The RNG states (python, numpy, torch, CUDA) and the counters are restored.
- The position of the prior's `IterableDataset` stream is not restored, so a resumed
  run is deterministic but not identical to an uninterrupted one.
- A stop (SIGTERM) happens in the middle of a step: at most one partly accumulated
  step is lost.
