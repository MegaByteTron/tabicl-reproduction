"""Datasets where the MS2 variants differ most.

    uv run python report/plots/ms2_examples.py <score dir> [--show <table id> ...]

The score dir holds the <method>_seed<seed>_step<step>.csv files of
`python -m tabicl_reproduction.score`. Writes report/ms2/figures/examples.pdf:
per dataset, how much the log loss rises at the last step when a component is
removed, against the number of training rows. Prints the largest effects and,
for every --show dataset, the scores of each method.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from ms2_analysis import COMPARISONS, FINAL_STEP, SEEDS, read_benchmark
from ms2_statistics import effect_rows, split_means
from style import COLORS, INK_MUTED, MS2_FIGURES, TEXT_WIDTH_IN, save, use_style

TITLES = {
    "no_target_embedding": "Without target embedding",
    "no_qassmax": "Without QASSMax",
}


def dataset_effects(scores: pd.DataFrame) -> pd.DataFrame:
    """Ablation minus full log loss at the last step, per comparison and
    dataset (positive: full is better): mean, min and max over the seeds."""
    per_dataset = split_means(scores, ["model", "seed", "checkpoint_step"])
    n_train = scores.groupby("table_id")["n_train"].mean()
    frames = []
    for ablation in COMPARISONS:
        effects = effect_rows(per_dataset, ablation)
        loss = effects[effects["metric"] == "log_loss"]
        summary = (
            loss.groupby(["table_id", "dataset"])["effect"]
            .agg(["mean", "min", "max"])
            .reset_index()
        )
        frames.append(summary.assign(comparison=ablation))
    effects = pd.concat(frames, ignore_index=True)
    return effects.assign(n_train=effects["table_id"].map(n_train))


def final_scores(scores: pd.DataFrame, table_id: str) -> pd.DataFrame:
    """Accuracy, log loss and calibration error of each method on one dataset
    at the last step, averaged over seeds and splits."""
    rows = scores[
        (scores["table_id"] == table_id) & (scores["checkpoint_step"] == FINAL_STEP)
    ]
    return rows.groupby("model")[["accuracy", "log_loss", "roc_auc", "ece"]].mean()


def plot_effects(effects: pd.DataFrame, outfile: Path) -> None:
    """One panel per comparison: a point per dataset (mean over seeds) with
    the seed range as a bar; the largest effect each way is named."""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.4))
    for ax, ablation in zip(axes, COMPARISONS, strict=True):
        rows = effects[effects["comparison"] == ablation]
        ax.axhline(0, color=INK_MUTED, lw=0.8)
        ax.errorbar(
            rows["n_train"],
            rows["mean"],
            yerr=[rows["mean"] - rows["min"], rows["max"] - rows["mean"]],
            fmt="o",
            ms=3,
            color=COLORS[0],
            elinewidth=0.6,
            alpha=0.8,
        )
        ranked = rows.sort_values("mean")
        for _, row in pd.concat([ranked.head(1), ranked.tail(1)]).iterrows():
            # Labels left of points near the right edge, so they stay inside.
            right = row["n_train"] > 1000
            ax.annotate(
                # The report font has no underscore.
                row["dataset"].replace("_", " "),
                (row["n_train"], row["mean"]),
                xytext=(-4 if right else 4, 0),
                textcoords="offset points",
                ha="right" if right else "left",
                va="center",
                fontsize=6,
            )
        ax.set_xscale("log")
        ax.set_title(TITLES[ablation])
        ax.set_xlabel("Training rows")
    axes[0].set_ylabel("Log loss increase")
    fig.tight_layout()
    save(fig, outfile)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scores", type=Path, help="folder of the score CSVs")
    parser.add_argument("--show", nargs="*", default=[], help="table ids to print")
    parser.add_argument("--out", type=Path, default=MS2_FIGURES)
    args = parser.parse_args()

    scores, _, coverage = read_benchmark([args.scores], [], SEEDS)
    incomplete = [run for run in coverage["runs"] if run["status"] != "complete"]
    if incomplete:
        names = ", ".join(f"{r['method']} seed {r['seed']}" for r in incomplete)
        raise SystemExit(f"incomplete runs: {names}")
    effects = dataset_effects(scores)
    plot_effects(effects, args.out / "examples.pdf")
    columns = ["dataset", "n_train", "mean", "min", "max"]
    for ablation in COMPARISONS:
        ranked = effects[effects["comparison"] == ablation].sort_values("mean")
        print(f"\n{ablation} minus full, log loss at step {FINAL_STEP}:")
        print(pd.concat([ranked.head(3), ranked.tail(3)])[columns].round(3))
    for table_id in args.show:
        print(f"\n{table_id}:\n{final_scores(scores, table_id).round(3)}")


if __name__ == "__main__":
    main()
