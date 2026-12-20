"""Vector figures for the matched MS2 benchmark contrasts."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from ms2_analysis import COMPARISONS, FINAL_STEP, STEPS
from ms2_statistics import NORMALIZED, RAW_METRICS, Benchmark
from needle import METHOD_COLORS as NEEDLE_COLORS
from style import COLORS, INK_MUTED, TEXT_WIDTH_IN, model_label, save, use_style

METHOD_LABELS = {
    "full": "Full",
    "no_target_embedding": "No target embedding",
    "no_qassmax": "No QASSMax",
}
METHOD_COLORS = NEEDLE_COLORS | {"no_target_embedding": COLORS[2]}
METRIC_LABELS = {
    "log_loss": r"Log-loss $\downarrow$",
    "roc_auc": r"ROC AUC $\uparrow$",
    NORMALIZED: r"Normalized log-loss $\downarrow$",
}
BASELINE_LINES = {
    "hist_gradient_boosting": (0, (5, 2)),
    "knn": (0, (2, 2)),
    "logistic_regression": (0, (5, 2, 1, 2)),
    "random_forest": (0, (1, 2)),
}


def learning_curves(benchmark: Benchmark, out: Path, mode: str) -> None:
    curves = benchmark.tables["learning_curves"]
    refs = benchmark.tables["baseline_references"]
    comparisons = [c for c in COMPARISONS if benchmark.cohorts[c]]
    metrics = ["log_loss", NORMALIZED, "roc_auc"]
    metrics = [
        m for m in metrics if curves.loc[curves["metric"].eq(m), "mean"].notna().any()
    ]
    use_style()
    fig, grid = plt.subplots(
        len(metrics),
        len(comparisons),
        squeeze=False,
        sharex=True,
        sharey="row",
        figsize=(TEXT_WIDTH_IN, 1.18 * len(metrics) + 1.02),
        layout="constrained",
    )
    for col, ablation in enumerate(comparisons):
        seeds = benchmark.cohorts[ablation]
        role = "Primary" if ablation == COMPARISONS[0] else "Secondary"
        grid[0, col].set_title(
            f"{role} | {METHOD_LABELS[ablation]}\nSeeds {', '.join(map(str, seeds))}"
        )
        for row, metric in enumerate(metrics):
            ax = grid[row, col]
            ref = refs[refs["comparison"].eq(ablation) & refs["metric"].eq(metric)]
            for entry in ref.itertuples():
                ax.axhline(
                    entry.mean, color=INK_MUTED, ls=BASELINE_LINES[entry.model], lw=0.85
                )
            for model in ("full", ablation):
                line = curves[
                    curves["comparison"].eq(ablation)
                    & curves["model"].eq(model)
                    & curves["metric"].eq(metric)
                ].sort_values("checkpoint_step")
                color = METHOD_COLORS[model]
                ax.plot(
                    line["checkpoint_step"],
                    line["mean"],
                    color=color,
                    marker="o",
                    ms=2.2,
                )
                if line["sd"].notna().any():
                    ax.fill_between(
                        line["checkpoint_step"],
                        line["mean"] - line["sd"],
                        line["mean"] + line["sd"],
                        color=color,
                        alpha=0.15,
                    )
            if col == 0:
                ax.set_ylabel(METRIC_LABELS[metric])
            if row == len(metrics) - 1:
                ax.set_xlabel("Pretraining step")
                ax.set_xticks(
                    [STEPS[i] for i in (0, 3, 6, 9)], ["1k", "4k", "7k", "10k"]
                )
    handles = [
        Line2D(
            [], [], color=METHOD_COLORS[m], marker="o", ms=2.2, label=METHOD_LABELS[m]
        )
        for m in ("full", *comparisons)
    ]
    handles += [
        Line2D([], [], color=INK_MUTED, ls=linestyle, lw=0.85, label=model_label(m))
        for m, linestyle in BASELINE_LINES.items()
        if m in set(refs["model"])
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=4)
    title = f"{mode.capitalize()} benchmark learning curves"
    if NORMALIZED in metrics and benchmark.normalization == "provisional":
        title += " | provisional normalization"
    fig.suptitle(title, fontsize=9)
    save(fig, out)


def final_comparison(benchmark: Benchmark, out: Path, mode: str) -> None:
    """Keep the main final figure on #36; both contrasts are in the tables."""
    ablation = COMPARISONS[0]
    seeds = benchmark.cohorts[ablation]
    data = benchmark.tables
    runs = data["run_metrics"].loc[lambda f: f["checkpoint_step"].eq(FINAL_STEP)]
    for_final = {
        label: rows[rows["comparison"].eq(ablation)]
        for label, rows in (
            ("run", runs),
            ("scores", data["final_checkpoint"]),
            ("seed", data["seed_effects"]),
            ("dataset", data["dataset_effects"]),
        )
    }
    use_style()
    fig, grid = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, 3.2), layout="constrained")
    for ax, title in zip(
        grid[0], ("Run scores", "Paired seeds", "Dataset effects"), strict=True
    ):
        ax.set_title(title)
    for row, metric in enumerate(RAW_METRICS):
        score, paired, datasets = grid[row]
        at_metric = {
            label: frame[frame["metric"].eq(metric)]
            for label, frame in for_final.items()
        }
        run, aggregate = at_metric["run"], at_metric["scores"]
        for i, method in enumerate(("full", ablation)):
            color = METHOD_COLORS[method]
            individual = run[run["model"].eq(method)].sort_values("seed")["value"]
            jitter = (
                np.linspace(-0.15, 0.15, len(individual))
                if len(individual) > 1
                else [0]
            )
            score.scatter(
                i + np.asarray(jitter),
                individual,
                facecolors="none",
                edgecolors=color,
                s=22,
                zorder=3,
            )
            mean = aggregate[aggregate["model"].eq(method)].iloc[0]
            score.errorbar(
                i,
                mean["mean"],
                yerr=None if np.isnan(mean["sd"]) else mean["sd"],
                color=color,
                fmt="D",
                ms=3,
                capsize=3,
                zorder=4,
            )
        score.set_ylabel(METRIC_LABELS[metric])
        score.set_xticks([0, 1], ["Full", "No target\nembedding"])
        score.set_xlim(-0.38, 1.38)
        seed = at_metric["seed"].sort_values("seed")
        paired.axhline(0, color=INK_MUTED, lw=0.8)
        paired.scatter(seed["seed"], seed["mean_effect"], c=METHOD_COLORS["full"], s=13)
        paired.set_xticks(seeds)
        paired.set_xlabel("Pretraining seed")
        paired.set_ylabel("Paired effect")
        values = np.sort(at_metric["dataset"]["mean_effect"])
        datasets.axvline(0, color=INK_MUTED, lw=0.8)
        datasets.step(
            np.r_[values[0], values],
            np.arange(len(values) + 1) / len(values),
            where="post",
            color=METHOD_COLORS["full"],
        )
        datasets.set_xlabel("Paired effect")
        datasets.set_ylabel("Dataset fraction")
    fig.suptitle(
        f"{mode.capitalize()} primary comparison at step {FINAL_STEP:,}\n"
        "Positive paired effects favor full",
        fontsize=9,
    )
    save(fig, out)
