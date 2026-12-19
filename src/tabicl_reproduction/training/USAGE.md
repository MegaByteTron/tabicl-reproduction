# Training: all options

Every option is a Hydra override on the command line, picked as `group=name`
(choose a preset) or `key=value` (change one value). Run everything from the
repo root. The short guide is in [README.md](README.md); this page lists every
option.

```bash
uv run python scripts/train.py [overrides ...]
```

Add `--cfg job` to any command to print the fully resolved config instead of
training. Use it to check what an override does and to see every default.

```bash
uv run python scripts/train.py model=tiny optimizer=muon --cfg job
```

## Quick recipes

`...` stands for the command above (`uv run python scripts/train.py`).

```bash
# Smoke test (seconds): tiny model, no benchmark evaluation
... model=tiny epochs=2 steps_per_epoch=3

# Local run: small model, evaluated on tabpfn_val after every epoch
... model=small evaluator=tabpfn_val epochs=5

# TabICLv2 recipe: Muon + warmup/cosine schedule
... model=small optimizer=muon scheduler=warmup_cosine evaluator=tabpfn_val

# Plain AdamW on CPU in full precision, fixed output folder
... model=tiny optimizer=adamw device=cpu precision=fp32 out_dir=outputs/my_run

# Continue a run (see "Resume" below)
... model=tiny epochs=4 resume=outputs/2026-11-10/21-35-02
```

## Top-level options

| Option | Default | Meaning |
|---|---|---|
| `epochs` | `10` | Number of epochs. |
| `steps_per_epoch` | `100` | Optimizer steps per epoch. An evaluation and a checkpoint follow every epoch. |
| `accum_steps` | `8` | Tables per optimizer step. Each forward pass sees one table; the gradients of `accum_steps` tables are averaged into one update. |
| `clip_norm` | `1.0` | Gradient-norm clipping. Use `clip_norm=null` to turn it off. |
| `device` | `auto` | `auto` (CUDA, then MPS, then CPU), or `cpu`, `cuda`, `mps`. |
| `precision` | `auto` | `auto` (bf16 on GPUs that support it, else fp32), `bf16` or `fp32`. |
| `log_every` | `10` | Log training metrics to `metrics.jsonl` every this many steps. |
| `checkpoint_every_min` | `20.0` | Also save `last.pt` every this many minutes. `last.pt` is always saved after each epoch. |
| `checkpoint_steps` | `null` | Optional list of distinct optimizer update counts to export as `step_<N>.pt`. Set the list before training. |
| `monitor` | `eval/log_loss` | Metric that decides `best.pt` (lower is better). Needs an evaluator. |
| `resume` | `null` | Run folder (or `last.pt`) to continue from. The data options come from the command line, not the old run: to continue a run from before random table sizes, add `data.n_samples=1024 data.max_samples=null`. |
| `out_dir` | `null` | Output folder. By default Hydra's `outputs/<date>/<time>/`. |
| `cfg.seed` | `0` | Seed for Python, numpy and torch. Written to `run.json`. |

The criterion is `CrossEntropyLoss(ignore_index=-1)`; `-1` marks a test row
whose class never appears in the training rows.

## Presets (`group=name`)

### `model=` (default `small`)

| Preset | `embed_dim` | `col/row/icl_num_blocks` | `col/row/icl_nhead` | Use |
|---|---|---|---|---|
| `paper` | 128 | 3 / 3 / 12 | 8 / 8 / 8 | Original TabICLv2 size |
| `small` | 96 | 2 / 2 / 4 | 4 / 4 / 4 | Experiments that fit in hours |
| `tiny` | 16 | 1 / 1 / 1 | 2 / 2 / 2 | Tests and smoke runs only |

Every preset has the same remaining defaults (`max_classes=10`,
`feature_group_size=3`, `n_cls_cols=4`, `n_cls_rows=128`). Override any value
with `model.<key>=...`, for example `model.embed_dim=32`. `max_classes` also
sets the prior's and the evaluator's class limit.

#### MS2 target-aware embedding ablation

`model.use_target_aware_embedding=true` is the default for `paper`, `small`,
and `tiny`. Set it to `false` to skip adding the training targets to the
feature embeddings before column attention. The ICL stage still gets the
training targets.

```bash
# Train the ablation
uv run python scripts/train.py model=small model.use_target_aware_embedding=false hydra.run.dir=outputs/ms2-no-target

# Evaluate its final weights
uv run python scripts/evaluate.py model=small model.use_target_aware_embedding=false checkpoint=outputs/ms2-no-target weights=model
```

The setting is saved in `.hydra/config.yaml`. Use the same setting when
resuming or evaluating: weights of the other setting fail to load, because
only the `true` model has `y_embed_in`. MS1 runs used `true`.

### `optimizer=` (default `adamw_sf`)

| Preset | What it is | Defaults |
|---|---|---|
| `adamw_sf` | AdamW schedule-free | `lr=1e-3`, `betas=[0.9, 0.999]`, `eps=1e-8`, `weight_decay=0.0`, `warmup_steps=200`, `r=0.0`, `weight_lr_power=2.0`, `foreach=true` |
| `adamw` | `torch.optim.AdamW` | `lr=1e-4`, `betas=[0.9, 0.999]`, `eps=1e-8`, `weight_decay=0.01`, `amsgrad=false` |
| `muon` | Muon on 2-D weight matrices, AdamW on everything else | `lr=8e-4`, `weight_decay=0.01`, `momentum=0.9`, `betas=[0.9, 0.999]` |

Override with `optimizer.<key>=...`, e.g. `optimizer.lr=1e-3`.

### `scheduler=` (default `constant`)

| Preset | What it is | Defaults |
|---|---|---|
| `constant` | Keeps the optimizer's learning rate (use with `adamw_sf`) | none |
| `warmup_cosine` | Linear warmup, then one cosine decay to `lr_end` | `warmup_proportion=0.01`, `lr_end=1e-7` |

The schedule covers `epochs * steps_per_epoch` steps.

### `data=` (default `prior`)

The training tables come from the synthetic prior, an endless stream.

| Option | Default | Meaning |
|---|---|---|
| `data.n_samples` / `data.max_samples` | `400` / `2560` | Rows per table: random between the two (log-uniform). `data.max_samples=null` gives exactly `n_samples` rows. |
| `data.n_train` | `0.8` | Training share of the rows (a float is a fraction, an int is a row count). |
| `data.min_features` / `data.max_features` | `2` / `100` | Range for the number of features per table. |
| `data.max_classes` | `${model.max_classes}` | Maximum number of classes per table. |
| `data.num_workers` | `$SLURM_CPUS_PER_TASK`, else `0` | Processes that generate tables in parallel. |
| `data.prefetch_factor` | `4` | Tables each worker prepares ahead. |

### `evaluator=` (default `none`)

| Preset | Meaning |
|---|---|
| `none` | No evaluation. No `eval/*` metrics, and `best.pt` is never written. |
| `tabpfn_val` | Scores the model on the real `tabpfn_val` OpenML tables after every epoch. Tables with more classes than `max_classes` are skipped. |

The first evaluation downloads the datasets, which takes a while. Each one is
stored by name, as `<folder>/<name>/features.parquet` and `target.parquet`. The
folder is `$TABICL_DATASETS_DIR` if set, else `/home/space/datasets/` inside a
SLURM job (the run stops with an error if that folder isn't mounted), else
`.cache/datasets/`.

### `cfg/wandb=` (default off)

`cfg/wandb=base` logs the same metrics to Weights & Biases (the template reads
`WANDB_API_KEY`, `WANDB_ENTITY` and `WANDB_PROJECT` from the environment or a
`.env` file). Options: `cfg.wandb.mode=online|offline`, `cfg.wandb.group=...`.

When the run ends, finished or stopped, two more things are uploaded:
`eval_datasets.jsonl` (the per-dataset scores; W&B only has their means) to
the run's **Files** tab, and `best.pt` and `model.pt` to a model artifact,
`model-<run id>`, in its **Artifacts** tab. `last.pt` stays on disk only.
Download a model with `wandb artifact get <entity>/<project>/model-<run id>:latest`.

### `cfg/job=` (default off)

`cfg/job=<preset>` submits the same command to the SLURM cluster instead of
running it locally. Presets: `test`, `gpu_2h`, `gpu_5h`, `sweep`. Change a
preset's resources with `cfg.job.<key>=...`, for example
`cfg.job.slurm_params.cpus_per_task=8`. See
[cluster/README.md](../../../cluster/README.md) for what they mean and how to
run on the cluster.

## What a run writes

Everything goes to one folder per run, `outputs/<date>/<time>/` (or `out_dir`):

| File | When | Contents |
|---|---|---|
| `last.pt` | After every epoch, every `checkpoint_every_min` minutes, and on a stop | Full trainer state, used to resume. Overwritten each time. |
| `best.pt` | After an epoch whose `monitor` value is the best so far | Metric-selected weights and metadata. Needs an evaluator. |
| `model.pt` | When training finishes, or on a stop for runs without a schedule | Latest evaluation weights and metadata. |
| `step_<N>.pt` | At an update listed in `checkpoint_steps` | Evaluation weights and fixed-step provenance. |
| `.hydra/checkpoint_config.yaml` | Before training | Resolved training config for fixed-step restoration. |
| `metrics.jsonl` | Every `log_every` steps, at each epoch end, and on a stop | One JSON row per log call. |
| `eval_datasets.jsonl` | After every evaluation | One row per dataset (accuracy, balanced accuracy, log loss, ROC AUC, ECE, time). |
| `run.json` | Written at the start, updated at the end | Commit, seed, device, hostname, `resumed_from`, and `end_time`, `status`, `step`, `epoch`, `signal`. |
| `.hydra/` | At the start | The resolved config and the overrides used. |

Read the logs with pandas:

```python
import pandas as pd

metrics = pd.read_json("outputs/<date>/<time>/metrics.jsonl", lines=True)
datasets = pd.read_json("outputs/<date>/<time>/eval_datasets.jsonl", lines=True)
```

`metrics.jsonl` mixes row types: training windows (`train/*`, `time/*`,
`speed/*`, `prior/*`), epoch summaries (`epoch/*` plus `eval/*` when an
evaluator is on), and a final `event: stopped` row after a stop. A column is
simply missing in rows of the other types.

## Stopping and resuming

- **Stop:** Ctrl-C, SIGTERM, and SLURM's SIGUSR2 (sent shortly before a time
  limit) let the current accumulation finish before saving `last.pt`. If
  training is between optimizer updates, it stops without starting another.
  The run writes a final `metrics.jsonl` row (`event: stopped`, `signal`,
  `progress/epoch`) and sets `status: stopped` in `run.json`.
- **Resume:** pass the old run folder. The model, optimizer, scheduler, step,
  epoch, main-process random state and total training time are restored.
  DataLoader workers restart their prefetch queues on resume.

  ```bash
  ... model=small epochs=10 resume=outputs/2026-11-10/21-35-02
  ```

  The new run writes to a new timestamped folder, and its `run.json` records
  `resumed_from`. Pass the old folder as `out_dir` too to keep writing into it
  (this overwrites its `run.json`, `last.pt`, `best.pt` and `model.pt`). Use
  the same model, optimizer and scheduler options as the original run, and an
  `epochs` value larger than the epochs already done.
- **Status values in `run.json`:** `finished`, `stopped`, or `failed`. A run without a
  `status` crashed or was killed without a signal.

## Metrics worth knowing

| Metric | Meaning |
|---|---|
| `train/loss`, `train/accuracy` | Training loss and accuracy on the prior's test rows, averaged over the window. |
| `epoch/loss`, `epoch/accuracy` | Same, averaged over the epoch. |
| `eval/accuracy`, `eval/balanced_accuracy`, `eval/log_loss`, `eval/roc_auc`, `eval/ece` | Mean over the `tabpfn_val` datasets (real data). ROC AUC is one-vs-rest. |
| `eval/n_datasets`, `eval/time_s` | Datasets evaluated and evaluation time. |
| `time/data`, `time/compute`, `time/train_total` | Seconds waiting for tables, seconds in forward/backward, and total training seconds (kept across resumes). |
| `speed/tables_per_sec` | Training throughput. |
| `train/grad_norm`, `train/lr`, `train/skipped_steps` | Gradient norm before clipping, current learning rate, and updates skipped because of a non-finite gradient. |

## MS2 fixed-step train and apply

`train_apply()` pre-trains on the synthetic prior, then uses each benchmark
table's training rows as context for predicting its test rows. The
**provisional defaults** are the existing `small` preset and 1,000 optimizer
updates (10 × 100), with training seed 0. The MS2 team still needs to confirm
the final preset, budget, and intermediate steps. An export is eligible for
application only if its attempted and completed update counts both reach
the predetermined step.

```python
from tabicl_reproduction.train_apply import train_apply

full = train_apply()
no_targets = train_apply(method="no_target_embedding")
no_qassmax = train_apply(method="no qassmax")
needle = train_apply(method="full", dataset="needle", seed=7)

# This run directory contains model.pt and .hydra/checkpoint_config.yaml.
restored = train_apply(checkpoint="outputs/ms2-full/training", training_step=1000)
```

`no target embedding` and `no_qassmax` are also accepted. `tabpfn_val` uses
OpenML splits 0 and 1 with the corrected baseline preprocessing and 2,048
training-row cap. Needle uses the dataset owner's default context grid
with dataset seed 0, independent of the prior seed. The ablations use
`model.use_target_aware_embedding=false` and `model.use_qassmax=false`,
respectively. The latter requires the QASSMax switch in the checkout.

A fresh call accepts a full training Hydra config as YAML or as a
`DictConfig`. To produce a YAML config, run `scripts/train.py` with
`--cfg job --resolve` and the desired preset and overrides. The method controls
the ablation flags. Benchmark evaluation is disabled during pre-training.
The optional `out_dir` saves `model.pt` and its effective Hydra config. The
saved weights use the schedule-free optimizer's evaluation weights.

Restoration accepts a run directory for `model.pt` or a path to a scheduled
weights file. Keep the run's `.hydra/checkpoint_config.yaml` with the weights.
The loader verifies the training configuration, seed, variant, selection
policy, and actual updates against the recorded plan. `training_step` defaults
to the final budget. Pass the step explicitly when restoring an intermediate
checkpoint. Pass `seed` to check the recorded pre-training seed, or `config`
to check the model configuration. Older weights without provenance and
metric-selected weights are ineligible for this entry point.

The result contains the canonical method, dataset, pre-training seed, actual update count,
and one record per table and split. Each successful record has CPU tensors
`predictions` of shape `[n_test]` and `probabilities` of shape
`[n_test, n_classes]`. Rows follow the prepared table's test order.
Probability columns follow `class_ids`, the consecutive encoded training
classes. Pass `row.y_true` and `row.probabilities` to
`tabicl_reproduction.results.compute_metrics`. It excludes labels encoded
as `-1` and needs at least one test label seen in training. Each skipped
or failed table has a status and reason.

### Learning curves from one run

Set `checkpoint_steps` in the standard training command. The proposed MS2
configuration below remains provisional pending issue #26. It schedules
10,000 optimizer updates at eight prior tables per update (80,000 tables).
Use a separate run directory per method and pre-training seed. Scheduled
training requires a disabled evaluator and bypasses metric checkpoint
selection.

```bash
uv run python scripts/train.py model=small cfg.seed=0 \
  epochs=10 steps_per_epoch=1000 accum_steps=8 \
  'checkpoint_steps=[1000,2000,3000,4000,5000,6000,7000,8000,9000,10000]' \
  hydra.run.dir=outputs/ms2-curve
```

```python
for step in range(1000, 10001, 1000):
    results = train_apply(
        checkpoint=f"outputs/ms2-curve/step_{step}.pt",
        training_step=step,
    )
    # Pass results.tables to the learning-curve evaluator.
```

The snapshots use the schedule-free evaluation weights and leave the
training weights intact. A skipped update or missing scheduled export fails
the run. An interrupted scheduled run exits with a failure status and saves
`last.pt` for continuation, while `model.pt` is published after all scheduled
exports and the optimizer update count are verified. The final snapshot and
`model.pt` contain the same weights. Preserve earlier snapshots with
`last.pt` when resuming with the same plan and seed. If Hydra creates a new
output directory, the resume copies earlier exports there. A standard resume
with changed settings or a legacy checkpoint can continue training without
a schedule, but its final weights lack verified fixed-step provenance.

### Command line and SLURM

Use `scripts/train.py` for all resumable MS2 training on SLURM. To submit
the scheduled training command above, add `cfg/job=gpu_5h` from the
configured cluster environment. For a continuation, submit the same
training options with `resume=<previous run directory>` and a new output
directory. Keep all MS2 training and resumes on the same integrated Git
revision. Use the same resolved training configuration for each run and
its resumes, including the variant, seed, total budget, and schedule.

Use `scripts/train_apply.py` to apply the verified checkpoints. The API
and CLI also support fresh pre-training for runs that can complete in one
invocation. Graceful SLURM stops and continuation use `scripts/train.py`.

```bash
uv run python scripts/train_apply.py method=full dataset=tabpfn_val \
  training_step=1000 hydra.run.dir=outputs/ms2-full

# Apply a completed scheduled run from the configured cluster environment.
python scripts/train_apply.py method=full dataset=needle \
  checkpoint=outputs/ms2-curve training_step=10000 cfg/job=gpu_2h
```

The CLI writes `predictions.pt` in the Hydra output directory, readable with
`torch.load(path, weights_only=True)`. Fresh runs put restorable weights
under `training/`. The CLI prints skipped and failed tables and exits with
a failure status if any table failed to load or predict.
