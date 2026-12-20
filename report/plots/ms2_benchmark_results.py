"""Generate the learning curves and tables for MS2 Sections 2.1 and 2.3."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from ms2_analysis import COMPARISONS, SEEDS, STEPS, coverage_report, validate
from ms2_figures import BASELINE_LINES, METHOD_COLORS, METHOD_LABELS
from ms2_statistics import NORMALIZED, RAW_METRICS, Benchmark, benchmark_summaries
from style import INK_MUTED, MS2_FIGURES, TEXT_WIDTH_IN, model_label, save, use_style

PRIMARY = COMPARISONS[0]
BASELINES = ("logistic_regression", "hist_gradient_boosting", "random_forest", "knn")
MODELS = ("full", *COMPARISONS)


def plot_learning(benchmark: Benchmark, out: Path) -> None:
    curves = benchmark.tables["learning_curves"].query("comparison == @PRIMARY")
    refs = (
        benchmark.tables["baseline_references"]
        .query("comparison == @PRIMARY")
        .set_index(["metric", "model"])["mean"]
    )
    use_style()
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 2.42))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=(0.16, 1),
        left=0.10,
        right=0.985,
        top=0.855,
        bottom=0.265,
        hspace=0.12,
        wspace=0.32,
    )
    loss = fig.add_subplot(grid[1, 0])
    high_loss = fig.add_subplot(grid[0, 0], sharex=loss)
    auc = fig.add_subplot(grid[:, 1], sharex=loss)
    for ax, metric, ylabel in (
        (loss, "log_loss", r"Log loss $\downarrow$"),
        (auc, "roc_auc", r"ROC AUC $\uparrow$"),
    ):
        for model in BASELINES:
            target = high_loss if ax is loss and model == "knn" else ax
            target.axhline(
                refs.loc[metric, model],
                color=INK_MUTED,
                ls=BASELINE_LINES[model],
                lw=0.9,
            )
        for model in ("full", PRIMARY):
            line = curves.query("metric == @metric and model == @model")
            line = line.sort_values("checkpoint_step")
            x, mean, sd = line["checkpoint_step"], line["mean"], line["sd"]
            color = METHOD_COLORS[model]
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.17)
            ax.plot(x, mean, color=color, marker="o", ms=2.4)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Pre-training step")
        ax.set_xticks(STEPS[::3], ["1k", "4k", "7k", "10k"])
        ax.set_xlim(700, 10300)

    loss.set_yticks([0.40, 0.45, 0.50, 0.55, 0.60, 0.65])
    loss.set_ylim(0.39, 0.66)
    auc.set_yticks([0.84, 0.86, 0.88, 0.90])
    auc.set_ylim(0.832, 0.901)
    high_loss.set_yticks([refs.loc["log_loss", "knn"]])
    high_loss.set_ylim(1.95, 2.13)
    high_loss.spines["bottom"].set_visible(False)
    high_loss.tick_params(axis="x", bottom=False, labelbottom=False)
    high_loss.grid(False)
    for ax, y in ((loss, 1), (high_loss, 0)):
        ax.plot(
            [0],
            [y],
            marker=[(-1, -0.5), (1, 0.5)],
            markersize=5,
            color=INK_MUTED,
            linestyle="none",
            transform=ax.transAxes,
            clip_on=False,
        )
    for ax in (loss, high_loss, auc):
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=METHOD_COLORS[m],
                marker="o",
                ms=2.4,
                label=METHOD_LABELS[m],
            )
            for m in ("full", PRIMARY)
        ],
        loc="upper center",
        ncols=2,
        bbox_to_anchor=(0.53, 0.995),
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=INK_MUTED,
                ls=BASELINE_LINES[m],
                lw=0.9,
                label=model_label(m),
            )
            for m in BASELINES
        ],
        loc="lower center",
        ncols=4,
        handlelength=3.0,
        columnspacing=1.5,
        bbox_to_anchor=(0.5, 0.008),
    )
    with plt.rc_context({"savefig.bbox": None}):
        save(fig, out)


def final_table(benchmark: Benchmark) -> list[str]:
    scores = benchmark.tables["final_checkpoint"].drop_duplicates(["model", "metric"])
    scores = scores.set_index(["model", "metric"])
    rows = [
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r"Method & Log loss $\downarrow$ & ROC AUC $\uparrow$ & Norm. log loss $\downarrow$ \\",
        r"\midrule",
    ]
    for model in (*MODELS, *BASELINES):
        cells = [METHOD_LABELS[model] if model in MODELS else model_label(model)]
        for metric in (*RAW_METRICS, NORMALIZED):
            row = scores.loc[model, metric]
            value = f"{row['mean']:.3f}"
            if row["n_seeds"]:
                value += rf" \pm {row['sd']:.3f}"
            else:
                # Align reference means with the pre-trained means above.
                value += r"\phantom{{}\pm 0.000}"
            cells.append(f"${value}$")
        if model == BASELINES[0]:
            rows.append(r"\midrule")
        rows.append(" & ".join(cells) + r" \\")
    return [*rows, r"\bottomrule", r"\end{tabular}"]


def signed(x: float) -> str:
    """x with 3 decimals and a sign; a value that rounds to zero is 0.000."""
    text = f"{x:+.3f}"
    return "0.000" if float(text) == 0 else text


def paired_table(benchmark: Benchmark) -> list[str]:
    columns = [(ablation, metric) for ablation in COMPARISONS for metric in RAW_METRICS]
    paired = benchmark.tables["seed_effects"].set_index(
        ["seed", "comparison", "metric"]
    )
    summary = benchmark.tables["seed_effect_summary"].set_index(
        ["comparison", "metric"]
    )
    rows = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Target embedding} & \multicolumn{2}{c}{QASSMax} \\",
        r"\cmidrule(lr){2-3} \cmidrule(l){4-5}",
        r"Seed & Log loss & ROC AUC & Log loss & ROC AUC \\",
        r"\midrule",
    ]
    for seed in SEEDS:
        cells = [
            f"${signed(paired.loc[(seed, *column), 'mean_effect'])}$"
            for column in columns
        ]
        rows.append(" & ".join([str(seed), *cells]) + r" \\")
    rows.append(r"\midrule")
    means = [f"${signed(summary.loc[column, 'mean_effect'])}$" for column in columns]
    sds = [f"${summary.loc[column, 'sd_effect']:.3f}$" for column in columns]
    rows.append(" & ".join(["Mean", *means]) + r" \\")
    rows.append(" & ".join(["Sample SD", *sds]) + r" \\")
    return [*rows, r"\bottomrule", r"\end{tabular}"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoring", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=MS2_FIGURES.parent)
    args = parser.parse_args()
    result = validate(
        [args.scoring], [args.baselines], [], mode="final", experiment="benchmark"
    )
    if not result.manifest["required_coverage_complete"]:
        parser.exit(1, coverage_report(result.manifest))
    benchmark = benchmark_summaries(result, normalize=True)
    plot_learning(benchmark, args.out / "figures" / "benchmark_target_embedding.pdf")
    tables = args.out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("benchmark_final", final_table(benchmark)),
        ("benchmark_paired", paired_table(benchmark)),
    ):
        (tables / f"{name}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
