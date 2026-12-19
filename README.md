# NanoTabICL: a minimal TabICLv2 implementation

| [Full TabICLv2 code](https://github.com/soda-inria/tabicl) | [TabICLv2 Paper](https://arxiv.org/abs/2602.11139) |
|----------------------------------------------------|------------------------|

This repository provides a short implementation of the [TabICLv2](https://arxiv.org/abs/2602.11139) architecture (<170 LOC)
and a slightly simplified implementation of the TabICLv2 prior (<330 LOC).
For using our pre-trained TabICLv2 model, 
please visit the [main repository](https://github.com/soda-inria/tabicl). (Pre-training code coming out soon.)

Compared to [nanoTabPFN](https://github.com/automl/nanoTabPFN),

- the model is TabICLv2, not TabPFN,
- we implement the full model (including RoPE, QASSMax, etc.) with speed optimizations
  (but without the inference wrappers + memory optimizations from the main repository),
- we implement regression as well,
- we provide a (slightly simplified but still well-performing) prior for dataset generation,
- we currently do not provide a sklearn interface,
- we currently do not provide pre-training code.
  For now, we refer to [nanoTabPFN](https://github.com/automl/nanoTabPFN) and
  the [nanoTabPFN speedrun](https://github.com/borawhocodess/modded-nanotabpfn) for pre-training code.
  
Note that this repo uses LayerNorm with bias, which is used by the classification checkpoint of TabICLv2,
while the regression checkpoint of TabICLv2 uses LayerNorm without bias.

## Repository structure

```
configs/                  Hydra-Zen settings of one training run (model, optimizer, experiment, ...)
scripts/                  entry points: python -m scripts.train / scripts.evaluate
cluster/                  train.sbatch (the one SLURM script) and how to use the cluster
src/tabicl_reproduction/
  model/                  NanoTabICLv2 (model.py), sklearn-style classifier, attention entropy
  prior/                  the synthetic table generator (prior)
  data/                   tables: prior stream, OpenML benchmarks, needle task, preprocessing
  training/               Lightning training: train(), the LightningModule, callbacks, evaluation
  train_apply.py          MS2: train or load a variant and predict on tabpfn_val / needle
  score.py, needle_eval.py  score trained checkpoints (tabpfn_val, needle)
  baselines.py, results.py  MS1 baselines and the shared results format
  viz/, explore.py        plots of tables and decision boundaries
tests/                    pytest suite (no network, no cluster)
results/                  scores as CSV (baselines, our runs); ms2_tabpfn/ for MS2
report/                   LaTeX report, its sections and the plot scripts
.devcontainer/, .github/  container image (built on a pushed tag) and CI
outputs/                  run folders and SLURM logs (git-ignored)
```

Training: [`src/tabicl_reproduction/training/README.md`](src/tabicl_reproduction/training/README.md).
Cluster: [`cluster/README.md`](cluster/README.md).

## Model usage

```python
from model import NanoTabICLv2
import torch

model = NanoTabICLv2(max_classes=10, out_dim=10)  # original model size
X_train_and_test = torch.randn(batch_size, n_train + n_test, n_cols)
y_train = torch.randint(10, size=(batch_size, n_train)).float()
y_test_pred_logits = model(X_train_and_test, y_train)

# if you want a smaller model + regression with 999 quantiles instead
# warning: for regression, you need to standardize y yourself (and backtransform the output)
model = NanoTabICLv2(
    max_classes=0,
    out_dim=999,
    embed_dim=96,
    col_num_blocks=2,
    row_num_blocks=2,
    icl_num_blocks=4,
    col_nhead=4,
    row_nhead=4,
    icl_nhead=4,
)
y_train = torch.randn(batch_size, n_train)
y_test_pred_quantiles = model(X_train_and_test, y_train)
```

Note that `X_train_and_test` is standardized inside the model (based on train only). 
We do not include other preprocessing options from TabICLv2 
since they are normally not part of the architecture.

## Nanoprior

In `prior.py`, we provide a concise and slightly simplified 
implementation of the TabICLv2 prior,
which nevertheless performs similarly well in our 
(smaller-scale) experiments. 
Changes compared to the TabICLv2 prior are:

- No correlated sampling of scalar variables / hyperparameters.
- Removed graph filtering (should be captured by dataset filtering anyway).
- No graph pruning of irrelevant nodes 
(can be a bit slower, but yields the same output).
- Categorical converters with cardinality k always use k dimensions,
never fewer.
- Kumaraswamy warping now affects the extracted dataset column, 
not the propagated value.
- Fixed the constant in the random EM function.
- The random activation used for random activation matrices 
follows the general random activation now 
by only using two of the four possible random power activation types.
- Use corrected categorical size limit of 100 instead of 10.
- Dataset filtering uses the same categorical sizes 
in every attempt until a non-filtered dataset is generated.
- fill NaN/inf with zero instead of discarding the whole dataset.
- (Use torch.sign() in random activation,
which has a different behavior at 0 than `2*(x>=0).float()-1`.)

Preprocessing code (outlier handling, standard scaling) 
is also not included as it could be done inside the model.

When running the file, it will generate a plot of some random datasets.

## Results

All models (baselines and ours) are scored by the same code in
`tabicl_reproduction/results.py` and saved as one CSV row per
(model, table, split): accuracy, balanced accuracy, log loss, ROC AUC and ECE,
plus the table size, timing and code version.

```python
from tabicl_reproduction.results import ResultsWriter, load_results

writer = ResultsWriter("results/random_forest.csv", model="random_forest")
writer.add(table, proba, source="tabpfn_val", table_id="31", split_seed=0, time_s=0.3)
writer.skip(
    table, "one class in training", source="tabpfn_val", table_id="40", split_seed=0
)

df = load_results("results/*.csv")  # all models in one DataFrame
```

`proba` holds the probabilities for all test rows, one column per training
class. Test rows whose class never appears in training (label -1) are left
out of the metrics. The module docstring lists every column.

## Baselines

k-NN, logistic regression, random forest and gradient-boosted trees
(scikit-learn defaults), each fitted from scratch on every table:

```bash
uv run python -m tabicl_reproduction.prior_val          # once: 1,600 prior tables
uv run python -m tabicl_reproduction.baselines --limit 20   # quick test
uv run python -m tabicl_reproduction.baselines          # full run + summary
```

`load_data("prior_val")` reads the saved prior tables
(`.cache/datasets/prior_val` locally, `/home/space/datasets/prior_val` on the
cluster), so every model is scored on the same tables.
`load_data("tabpfn_val", split_seed=1)` gives a second train/test split.

For the OpenML baselines alone, run from the repo root with a fresh output
directory. Both commands score split seeds 0 and 1, with at most 2,048
training rows per dataset. The smoke command uses the first 20 datasets.

```bash
uv run python -m tabicl_reproduction.baselines --source tabpfn_val --limit 20 --out results_ms2_tabpfn_smoke
uv run python -m tabicl_reproduction.baselines --source tabpfn_val --out results_ms2_tabpfn
```

The cache holds `<dataset>/features.parquet` and `<dataset>/target.parquet`
under `TABICL_DATASETS_DIR` when set, `.cache/datasets` locally, or
`/home/space/datasets` in a SLURM job. The runner downloads missing datasets.
New cache entries include categorical column names. Legacy entries without
that list need access to the OpenML feature metadata, which OpenML can also
serve from its local metadata cache.

On OpenML, each baseline fits its preprocessing on the training rows of each
split. Missing categorical values have their own one-hot indicator. Unseen
categories produce an all-zero block. Numeric nulls use the training mean,
and only k-NN and logistic regression scale the numeric columns. All four
estimators receive dense input. TabICL continues to use integer codes, and
the results report the original feature count. OpenML fit or prediction
errors are logged, recorded as skipped rows, and give the command a failing
exit status.

To share the tables, copy the folder to the cluster and make it readable:

```bash
scp -r .cache/datasets/prior_val <user>@<cluster>:/home/space/datasets/
ssh <user>@<cluster> chmod -R a+rX /home/space/datasets/prior_val
```

## Scoring our model

A finished training run is scored on the same tables, with the same code:

```bash
uv run python -m tabicl_reproduction.score <run dir> --limit 5    # quick test
uv run python -m tabicl_reproduction.score <run dir>              # last weights (checkpoints/last.ckpt)
uv run python -m tabicl_reproduction.score <run dir> --weights step_1000 step_2000  # step checkpoints
```

It scores tabpfn_val (`--source all` adds the saved prior tables) and writes one
file per step, `results/ms2_tabpfn/<method>_seed<seed>_step<step>.csv`, for
example `results/ms2_tabpfn/full_seed42_step1000.csv`, next to the baselines.
Step checkpoints exist when the run was trained with `experiment.save_every=1000`
(`experiment=ms2`: 10k steps, weights every 1k, the same budget for every variant;
`sbatch cluster/train.sbatch experiment=ms2 experiment.seed=1 model.use_qassmax=false`).
Runs trained before the Lightning refactor (`cfg.seed`, `step_<N>.pt`) are read too. The method (`full`, `no_target_embedding`, `no_qassmax`)
and the seed come from the run's config and the checkpoint. Then it updates
`results/ms2_tabpfn/summary.txt`. A step that is already scored is refused before
anything runs. Each prediction is the average over 8 column orders,
because the model depends on the order of the columns. Run it from the repo
root (locally, or in the container shell on the cluster), not as a SLURM job:
the results are written to `results/` of your checkout. On a
GPU, add `--device cuda`.

The needle experiment and the task sheet's `train_apply` use the same runs:

```bash
uv run python -m tabicl_reproduction.needle_eval <run dir> --weights step_10000
uv run python -m tabicl_reproduction.train_apply method=no_qassmax checkpoint=<run dir> step=10000
```

Without `checkpoint=`, `train_apply` first trains the method with `experiment=ms2`
into `runs/<method>/seed_<seed>`; predictions are saved as `predictions.pt` in the
Hydra output folder. From Python: `train_apply(method, dataset, seed=..., step=...)`.

## Updates

- 2026/08/17: Replace class-embedding with one-hot + linear, which has a bias compared to the nn.Embedding used before, and matches the full model implementation.
- 2026/06/10: Add nanoprior. 
Bugfix based on [#2](https://github.com/soda-inria/nanotabicl/issues/2): Subtract mean when standardizing input data.
- 2026/03/25: Add faster + cached RoPE implementation based on the TabICLv2 version (warning: this permutes the neurons, so it's not compatible with older nanotabicl checkpoints).
