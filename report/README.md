# Report

One folder per milestone, each a full LaTeX report built from the ISIS
template. The figure scripts in `plots/` are shared.

```
report/
├── ms1/                      Milestone 1 report (submitted, tag ms1)
├── ms2/                      Milestone 2 report
│   ├── report_template.tex   main file: preamble + one \input per section
│   ├── report_template.bib   references (BibTeX)
│   ├── macros.tex            shared names (\tabicl{}, \tabpfnval{}) and \todo{}
│   ├── sections/             one file per section of the task sheet (see below)
│   └── figures/              generated figures (PDF), committed
└── plots/                    scripts that make the figures of every milestone
```

The sections follow the report part of each task sheet; each file lists that
section's guiding questions as comments.

**Milestone 2** (`ms2/sections/`):

| File | Section | Points |
|---|---|---|
| `01_methodology.tex` | Methodology | 2 |
| `02_results.tex` | Results | 4 |
| `03_discussion.tex` | Discussion | 3 |
| `04_ai_usage.tex` | Use of AI tools (required) | – |

Implementation (1 point) is the code (`train_apply()`), not a section.

**Milestone 1** (`ms1/sections/`):

| File | Section | Points |
|---|---|---|
| `02_dataset_overview.tex` | Dataset overview | 4 |
| `03_baseline_evaluation.tex` | Baseline and evaluation | 3 |
| `04_discussion.tex` | Discussion | 2 |
| `05_ai_usage.tex` | Use of AI tools (required) | – |

Rules from the task sheets: at most 10 pages (the AI section does not count),
no code in the report, submit the PDF on ISIS, and tag the submitted commit
`ms1` / `ms2`.

## Build

In VS Code (LaTeX Workshop), open any `.tex` file and save: the PDF rebuilds
and opens next to it. Section files start with `% !TEX root =
../report_template.tex`, so saving a section builds the whole report.
Double-click in the PDF jumps to the source line.

From a terminal: `cd report/ms2 && latexmk -pdf report_template.tex`.

## Writing

- One paragraph, one idea. As much as necessary, as little as possible.
- Labels: `sec:`, `fig:`, `tab:` + a short name. Reference with `\Cref{fig:...}`
  (writes "Figure 1"), so numbers never go stale.
- Mark open points with `\todo{...}` (red in the PDF); remove all before
  handing in.
- Cite with `\citet{key}` in running text ("Author (2025) show ...") and
  `\citep{key}` otherwise ("... (Author, 2025)"). Add the BibTeX entry to
  that milestone's `report_template.bib`; Google Scholar and the paper's
  arXiv page export it.

## Figures

Every figure is made by a script in `plots/`, never by hand, so it can be
remade when the results change.

### Milestone 2 (into `ms2/figures/`)

The needle figures, from `results/needle.csv` and one run per method with the
same seed (for the decision boundaries):

```bash
uv run python report/plots/needle.py results/needle.csv \
  --runs runs/full/seed_42 runs/no_qassmax/seed_42 --weights step_10000
```

| Figure | Shows |
|---|---|
| `needle` | accuracy and attention entropy against the number of irrelevant samples |
| `needle_boundaries` | decision boundaries of both methods at 1K and 15K negatives |

The datasets where the variants differ most, from the folder of score CSVs
(`<method>_seed<seed>_step<step>.csv`); `--show` prints the scores of each
method on those datasets:

```bash
uv run python report/plots/ms2_examples.py results/ms2_scoring --show 42532
```

| Figure | Shows |
|---|---|
| `examples` | log loss increase without each component, per dataset, against the number of training rows |

### Milestone 1 (into `ms1/figures/`)

One command makes all of them from the training run and the results CSVs
(`results/*.csv` by default):

```bash
uv run python report/plots/make_figures.py outputs/runs/<date>/<time>
```

| Figure | Shows |
|---|---|
| `training` | (a) training loss on the prior, (b) `tabpfn_val` log loss, (c) our `tabpfn_val` ROC AUC with the baselines as lines, over the steps |
| `roc_auc_differences` | per-table ROC AUC of ours minus each baseline (box plots, wins:losses), prior vs. OpenML |
| `per_dataset` | our ROC AUC vs. the best baseline's, one point per table |
| `roc_auc_by_category` | mean ROC AUC by number of classes, features and training rows |
| `confusion_matrices` | ours vs. the best baseline on the OpenML table we win most / lose most |

The Section 2 figures need the data, not a run, so they have their own command:

```bash
uv run python -m tabicl_reproduction.explore   # report/ms1/data_stats.csv
uv run python report/plots/data_overview.py
```

| Figure | Shows |
|---|---|
| `example_tables` | `show()` on the first 3 saved prior tables and 3 OpenML tables |
| `table_shapes` | share of tables per training rows, features and classes, prior vs. OpenML |

The plot code is in `plots/training_curves.py` (run logs), `plots/comparison.py`
(results CSVs) and `plots/confusion.py`; every function takes the data and an
`outfile`. They share `plots/style.py`: same fonts, colors (one per model) and
width, saved as vector PDF into `ms<N>/figures/`. To add a figure, write a
function next to the others, call `save(fig, outfile)`, add it to the
milestone's script and a test in `tests/report/`. Then in a section:

```latex
\begin{figure}
  \centering
  \includegraphics[width=\linewidth]{<name>}
  \caption{What is shown: axes, data, run. No interpretation here.}
  \label{fig:<name>}
\end{figure}
```

Checklist (from the course's report guidelines):

- Caption describes what is shown; the interpretation is in the text.
- Referenced and explained in the text: what can be seen, does it make sense?
- Axis labels with units, a legend when there is more than one line.
- Same axis limits for figures that are compared.
- Readable colors (the shared palette is colorblind-safe), vector PDF.

## MS2 input validation

Run this from the repository root with its Python environment. Pass the raw
files or their directories explicitly. The validator reads nested scoring
directories and the flat scorer layout, including when corrected baselines and
scoring CSVs share a directory.

```bash
artifacts=/path/to/ms2-artifacts  # holds results/ms2_scoring/ and runs/
reports=$(mktemp -d)
uv run python report/plots/ms2_analysis.py --mode exploratory \
  --scoring "$artifacts/results/ms2_scoring" \
  --baselines results/ms2_tabpfn --training "$artifacts/runs" \
  --out "$reports/exploratory"
```

Add `--needle /path/to/needle.csv` when #37 exports the real final-step results.
With no needle inputs, the report records the panel as absent. The reports are
`coverage.txt` and `provenance.json`. The output directory must be new and
outside any raw input directory.

The default report covers both experiments. Use `--experiment benchmark` or
`--experiment needle` to gate only the selected experiment. Exploratory mode
returns 0 for valid partial coverage. Final mode returns 1 for missing required
coverage and still writes diagnostics. Invalid inputs return 2 in either mode.
Missing keys, missing checkpoint files, and unfinished `.csv.partial` files
appear separately. Partial files contribute no rows. Rows marked skipped or
with undefined metrics require a separate, approved exclusion policy before
they can enter this analysis.

The default cohort is seeds 42–46. Use `--seeds` to explicitly select another
cohort and supply only artifacts from that cohort. The pilot eligibility of
seed 42 still requires team confirmation. The benchmark gate checks all
three methods, ten exact checkpoints and every dataset × split key, plus the
four corrected baseline files. A seed enters a paired benchmark comparison
only when both methods cover its entire checkpoint grid. The needle gate
checks both methods, dataset seed 0, step 10000 and all seven context sizes.
Provenance gaps are recorded separately from coverage. Available checkpoint
metadata and hashes are read without model inference.

Raw log-loss is the primary outcome. The proposed exploratory normalization
first averages the two splits for each dataset, then uses that dataset's four
corrected baseline losses to fix its minimum and maximum. The transform is
`(loss - minimum) / (maximum - minimum)` for both model and reference scores.
Values may fall outside `[0, 1]`. A zero baseline range leaves the normalized
value undefined and must be reported with the normalized denominator. This
formula is pending final approval and has no verified equivalence to Figure 10.
The validator itself computes no normalized values or other statistics.

## MS2 analysis and report generation

Use the same inputs as the validator and select the experiment whose outputs
you want. This command regenerates the exploratory benchmark PDFs, CSVs,
LaTeX tables, coverage report and provenance manifest from the current real
artifacts. Omit the output directory from version control.

```bash
artifacts=/path/to/ms2-artifacts  # holds results/ms2_scoring/ and runs/
reports=$(mktemp -d)
MPLBACKEND=Agg uv run python report/plots/ms2_report.py --mode exploratory \
  --scoring "$artifacts/results/ms2_scoring" --baselines results/ms2_tabpfn \
  --training "$artifacts/runs" --out "$reports/exploratory"
```

Append `--needle /path/to/needle.csv` when the canonical #37 output is available.
Use `--mode final --experiment benchmark` or `--mode final --experiment needle`
for independent final gates. With `--experiment both`, an incomplete gate
returns 1 and withholds that experiment's figures and tables. A complete
experiment can still generate its outputs. Final benchmark figures and tables
default to raw metrics. Supply
`--approve-normalization corrected-baseline-minmax` only after the team
approves that specific transform for final use. The CSV and tables report the
dataset denominator, and `normalization_ranges.csv` records ineligible
datasets and their reasons. Exploratory raw curves can still use the full
matched model panel when a classical reference lacks coverage. An incomplete
classical reference is omitted from the raw reference lines. The LaTeX fragments use `booktabs` and
`longtable`. A dash denotes an unavailable value.

Average the two split scores within each dataset. Weight datasets equally
within a run. At every checkpoint in a contrast, use the same cohort of seeds
for which both methods have the full checkpoint grid. Across-seed SD uses
`ddof=1` and is unavailable for one seed. Report seed-level win rates with all
matched datasets, including ties, in the denominator. Round signed differences
to 12 decimal places only for win, tie and loss classification and the rank
test. Effects and means retain their unrounded values in the CSVs.
For raw log-loss the effect is ablation minus full. For ROC AUC it is full
minus ablation. The sign counts in `seed_effect_summary` refer to the
direction of the seed-level mean effects. The sign counts in
`dataset_effects` refer to the effects across seeds separately for each
dataset. A reversal requires a positive and a negative effect.

The primary two-sided signed-rank analysis uses only raw log-loss at exactly
step 10000 for full versus no target embedding. The paired split differences
are averaged within each dataset and then across the matched seeds. This gives
one observation per OpenML dataset. SciPy ranks the rounded absolute
differences with average ranks for ties, drops zero differences under
`zero_method="wilcox"`, and uses a reproducible permutation calculation with
up to 99,999 sign permutations and RNG seed 42. The all-zero case is listed
as statistic 0 and p-value 1 by convention. The test assumes independent
dataset differences with a distribution symmetric about zero under the null.
Common dataset origins can limit that assumption. The result is conditional on
the selected seed cohort and evaluation panel. Exploratory and single-seed
tests cannot establish statistical significance across pretraining seeds.

Suggested captions for the generated figures

- **Benchmark learning curves.** Split-averaged, equal-dataset-weight scores by
  checkpoint for the labeled matched cohorts. Bands show sample SD across
  seeds where defined. Dashed styles identify the corrected classical
  references. The raw log-loss panel includes the k-NN reference. The
  normalized panel uses the fixed corrected-baseline ranges when enabled.
- **Primary checkpoint comparison.** Raw benchmark results at step 10000.
  Open circles show individual seeds. Diamonds and bars show means and sample
  SD where defined. The middle panels show paired mean effects for each seed.
  The right panels show empirical cumulative distributions over the
  seed-averaged dataset effects. Positive effects favor the full model.
  The secondary no-QASSMax comparison appears in the learning curves and tables.
- **Needle uncertainty.** Accuracy and normalized attention entropy at step
  10000 on the fixed dataset-seed-0 panel. Thin traces show individual
  pretraining seeds. Thick curves and bands show means and sample SD where
  defined. The dashed accuracy curve is the existing 1-NN reference. Needle
  effects use full minus no-QASSMax. Higher entropy means more diffuse
  attention. The uncertainty report reuses #37's evaluation rows and leaves
  the decision-boundary figures to #37.
