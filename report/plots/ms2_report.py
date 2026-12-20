"""Generate reproducible figures and tables from the validated MS2 inputs."""

import sys
from pathlib import Path

import pandas as pd
from ms2_analysis import (
    COMPARISONS,
    FINAL_STEP,
    Validation,
    input_parser,
    validate_arguments,
    write_diagnostics,
)
from ms2_figures import METHOD_LABELS, final_comparison, learning_curves
from ms2_statistics import NORMALIZATION, benchmark_summaries, needle_summaries
from needle import plot_curves

# CSVs retain all fields. The LaTeX views keep the columns needed to read each
# result and put repeated comparison, metric and cohort labels above the table.
TABLE_COLUMNS = {
    "run_metrics": "model seed checkpoint_step value n_datasets",
    "learning_curves": "model checkpoint_step mean sd n_seeds n_datasets",
    "baseline_references": "model mean n_datasets",
    "final_checkpoint": "model checkpoint_step mean sd n_seeds n_datasets",
    "dataset_seed_effects": "table_id seed effect",
    "dataset_effects": "table_id mean_effect sd_effect n_seeds wins ties losses",
    "log_loss_examples": "dataset favors mean_effect sd_effect",
    "seed_effects": "seed mean_effect wins ties losses win_rate n_datasets",
    "seed_effect_summary": "mean_effect sd_effect n_seeds wins ties losses mean_win_rate sd_win_rate",
    "wilcoxon": "statistic p_value median_effect n_datasets n_nonzero n_seeds",
    "normalization_ranges": "table_id minimum maximum range status",
    "needle_runs": "method seed n_negative value",
    "needle_summary": "method n_negative mean sd n_seeds",
    "needle_seed_effects": "seed n_negative effect",
    "needle_effect_summary": "n_negative mean sd n_seeds",
}
HEADINGS = {
    "checkpoint_step": "Step",
    "table_id": "OpenML ID",
    "n_datasets": "Datasets",
    "n_nonzero": "Nonzero",
    "n_seeds": "Seeds",
    "n_negative": "Negatives",
    "sd": "SD",
    "sd_effect": "Effect SD",
    "mean_effect": "Mean effect",
    "sd_win_rate": "Win SD",
    "mean_win_rate": "Win mean",
    "p_value": "p-value",
    "median_effect": "Median effect",
}
DISPLAY = METHOD_LABELS | {
    "hist_gradient_boosting": "Gradient boosting",
    "knn": "k-NN",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "log_loss": "Log-loss",
    "normalized_log_loss": "Normalized log-loss",
    "roc_auc": "ROC AUC",
    "accuracy": "Accuracy",
    "attention_entropy": "Normalized attention entropy",
    "exploratory": "Exploratory",
    "final": "Final",
    "provisional": "Provisional normalization",
    "approved": "Approved normalization",
    "exploratory_conditional": "Exploratory conditional test",
    "final_conditional": "Final conditional test",
    "all_zero": "All differences zero",
    "zero_range": "Zero range",
    "missing_reference": "Missing reference",
    "eligible": "Eligible",
}
SPECIAL = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_\allowbreak{}",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
)


def latex_cell(value) -> str:
    if pd.isna(value):
        return r"\textemdash{}"
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value).translate(SPECIAL)


def write_latex(frame: pd.DataFrame, name: str, out: Path) -> None:
    columns = TABLE_COLUMNS[name].split()
    if frame.empty:
        out.write_text("\\noindent\\emph{No eligible rows.}\\par\n", encoding="utf-8")
        return
    groups = [
        key
        for key in (
            "mode",
            "comparison",
            "metric",
            "cohort",
            "inference_scope",
            "test_status",
            "step",
            "comparison_step",
            "dataset_seed",
            "normalization",
        )
        if key in frame.columns
    ]
    text_columns = {"model", "method", "dataset", "favors", "status"}
    layout = "".join(
        r"p{.40\linewidth}" if key == "dataset" else "l" if key in text_columns else "r"
        for key in columns
    )
    header = (
        " & ".join(HEADINGS.get(c, c.replace("_", " ").capitalize()) for c in columns)
        + r" \\"
    )
    lines = [r"% Requires booktabs and longtable."]
    for key, block in frame.groupby(groups, sort=False, dropna=False):
        values = key if isinstance(key, tuple) else (key,)
        labels = []
        for field, value in zip(groups, values, strict=True):
            if value in ("not_applied", "disabled"):
                continue
            prefix = {
                "cohort": "Seeds ",
                "comparison_step": "Step ",
                "step": "Step ",
                "dataset_seed": "Dataset seed ",
            }.get(field, "")
            labels.append(latex_cell(prefix + DISPLAY.get(str(value), str(value))))
        stage = r" \quad ".join(labels)
        lines.extend(
            [
                r"\par\smallskip\noindent\textit{" + stage + r"}\par\nopagebreak",
                r"\begingroup\small",
            ]
        )
        environment = "longtable" if len(block) > 18 else "tabular"
        lines.extend(
            [
                rf"\begin{{{environment}}}{{@{{}}{layout}@{{}}}}",
                r"\toprule",
                header,
                r"\midrule",
            ]
        )
        if environment == "longtable":
            lines.append(r"\endhead")
        for row in block[columns].itertuples(index=False, name=None):
            cells = [
                latex_cell(
                    DISPLAY.get(str(value), value)
                    if field in {"model", "method", "favors", "status"}
                    else value
                )
                for field, value in zip(columns, row, strict=True)
            ]
            lines.append(" & ".join(cells) + r" \\")
        lines.extend([r"\bottomrule", rf"\end{{{environment}}}", r"\par\endgroup"])
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_tables(tables: dict[str, pd.DataFrame], out: Path) -> None:
    out.mkdir(exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False)
        write_latex(frame, name, out / f"{name}.tex")


def build_report(result: Validation, out: Path, *, approve_normalization: bool) -> dict:
    manifest = result.manifest
    mode = manifest["mode"]
    experiment = manifest["requested_experiment"]
    stages = {}
    if experiment in ("benchmark", "both"):
        coverage = manifest["benchmark"]
        if mode == "final" and not coverage["complete"]:
            stages["benchmark"] = {"status": "incomplete"}
        elif not any(coverage["matched_seeds"].values()):
            stages["benchmark"] = {"status": "no_matched_seed"}
        else:
            benchmark = benchmark_summaries(
                result, normalize=mode == "exploratory" or approve_normalization
            )
            export_tables(benchmark.tables, out / "tables")
            learning_curves(benchmark, out / "figures" / "benchmark_learning.pdf", mode)
            if benchmark.cohorts[COMPARISONS[0]]:
                final_comparison(
                    benchmark, out / "figures" / "benchmark_final.pdf", mode
                )
            stage = {"status": "generated", "normalization": benchmark.normalization}
            if "normalization_ranges" in benchmark.tables:
                counts = benchmark.tables["normalization_ranges"][
                    "status"
                ].value_counts()
                stage["normalization_dataset_counts"] = {
                    key: int(count) for key, count in counts.items()
                }
            stages["benchmark"] = stage
    if experiment in ("needle", "both"):
        coverage = manifest["needle"]
        if mode == "final" and not coverage["complete"]:
            stages["needle"] = {"status": coverage["status"]}
        else:
            tables = needle_summaries(result)
            if tables:
                export_tables(tables, out / "tables")
                seeds = coverage["matched_seeds"]
                rows = result.needle[result.needle["seed"].isin(seeds)]
                plot_curves(
                    rows,
                    out / "figures" / "needle_uncertainty.pdf",
                    step=FINAL_STEP,
                    seed_sd=True,
                    title=f"{mode.capitalize()} needle | seeds {', '.join(map(str, seeds))}",
                )
            stages["needle"] = {
                "status": "generated"
                if tables
                else "absent"
                if not coverage["rows"]
                else "no_matched_seed"
            }
    return stages


def main() -> int:
    parser = input_parser(__doc__)
    parser.add_argument(
        "--approve-normalization",
        choices=(NORMALIZATION,),
        help="allow this exact normalization definition in final outputs",
    )
    args = parser.parse_args()
    try:
        out, result = validate_arguments(args)
        out.mkdir(parents=True, exist_ok=False)
        stages = build_report(
            result, out, approve_normalization=args.approve_normalization is not None
        )
        result.manifest["report"] = stages
        result.manifest["metric_definitions"] = {
            "log_loss": "Mean negative natural log of clipped true-class probability. Lower is better.",
            "roc_auc": "Binary or macro one-vs-rest on present test classes. Higher is better.",
            "normalized_log_loss": "Per-dataset (loss - corrected baseline minimum) / baseline range.",
            "accuracy": "Fraction of the 20 needle test points classified correctly.",
            "attention_entropy": "Test-to-training attention entropy divided by log(n_train).",
            "sd": "Sample standard deviation across independent pretraining seeds (ddof=1).",
            "benchmark_effect": "Ablation minus full for log-loss. Full minus ablation for ROC AUC.",
            "needle_effect": "Full minus no_qassmax for accuracy and entropy.",
            "win_rate": "Wins divided by all matched datasets, including ties.",
        }
        print(write_diagnostics(out, result), end="")
        for experiment, stage in stages.items():
            print(f"{experiment}: {stage['status']}")
    except (ValueError, OSError) as error:
        print(f"MS2 report error: {error}", file=sys.stderr)
        return 2
    if args.mode == "final" and not result.manifest["required_coverage_complete"]:
        print("Incomplete final deliverables were withheld.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
