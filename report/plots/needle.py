"""Figures of the needle-in-a-haystack experiment.

    uv run python report/plots/needle.py results/needle.csv --runs <run dir> ...

results/needle.csv comes from `python -m tabicl_reproduction.needle_eval`.
Writes report/figures/needle.pdf (accuracy and attention entropy against the
number of irrelevant samples) and, with --runs (one run per method, same
training seed), needle_boundaries.pdf: the decision boundaries of each method at
1K and 15K negatives.
"""

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.typing import RcKeyType
from sklearn.neighbors import KNeighborsClassifier
from style import (
    COLORS,
    FIGURES_DIR,
    INK_MUTED,
    RC_PARAMS,
    TEXT_WIDTH_IN,
    save,
    use_style,
)

from tabicl_reproduction.data.needle import NeedleDataset, mark_anchor, needle_table
from tabicl_reproduction.model.classifier import NanoTabICLv2Classifier
from tabicl_reproduction.model.model import NanoTabICLv2
from tabicl_reproduction.needle_eval import load_run
from tabicl_reproduction.training.checkpoint import load_model
from tabicl_reproduction.viz import DecisionBoundary, show

METHODS = {"full": "QASSMax", "no_qassmax": "Plain softmax"}
METHOD_COLORS = {"full": COLORS[0], "no_qassmax": COLORS[1]}


def size_label(n: int) -> str:
    """512 -> "512", 1024 -> "1K", 15000 -> "15K"."""
    return f"{round(n / 1000)}K" if n >= 1000 else str(n)


def one_dataset_seed(df: pd.DataFrame) -> int:
    """The needle dataset seed of the results; they must all use the same one."""
    seeds = df["dataset_seed"].unique()
    if len(seeds) != 1:
        raise ValueError(f"expected one needle dataset seed, got {sorted(seeds)}")
    return int(seeds[0])


def final_step(df: pd.DataFrame, step: int | None = None) -> int:
    """The step to plot (default: the last one in the results); every
    (method, seed) run must have it, so a missing run can't go unnoticed."""
    step = int(df["step"].max()) if step is None else step
    at_step = df[df["step"] == step]
    runs = set(zip(df["method"], df["seed"], strict=True))
    missing = sorted(runs - set(zip(at_step["method"], at_step["seed"], strict=True)))
    if missing:
        names = ", ".join(f"{method} seed {seed}" for method, seed in missing)
        raise ValueError(f"no results at step {step} for {names}")
    return step


def nearest_neighbor_accuracy(sizes, dataset_seed: int) -> list[float]:
    """1-NN accuracy on the same tables: right only where the anchor is the
    closest training row."""
    accuracy = []
    for table in NeedleDataset(sizes, dataset_seed):
        knn = KNeighborsClassifier(1).fit(table.X_train, table.y_train)
        accuracy.append(
            float((knn.predict(table.X_test) == table.y_test.numpy()).mean())
        )
    return accuracy


def plot_curves(
    df: pd.DataFrame,
    outfile: Path,
    step: int | None = None,
    *,
    seed_sd: bool = False,
    title: str | None = None,
) -> plt.Figure:
    """Accuracy and entropy against n_negative at one step (default: the last
    one): a thin line per training seed and a thick mean line."""
    step = final_step(df, step)
    df = df[df["step"] == step]
    # The means are only comparable if every run has the same sizes and both
    # methods have the same seeds.
    sizes_per_run = df.groupby(["method", "seed"])["n_negative"].agg(frozenset)
    seeds_per_method = df.groupby("method")["seed"].agg(frozenset)
    if df.empty or sizes_per_run.nunique() > 1 or seeds_per_method.nunique() > 1:
        raise ValueError(f"the runs at step {step} differ in seeds or sizes")
    dataset_seed = one_dataset_seed(df)
    sizes = sorted(df["n_negative"].unique())

    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.0))
    for ax, column, label in [
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "attention_entropy", r"Attention entropy / $\log n$"),
    ]:
        for method in [m for m in METHODS if m in set(df["method"])]:
            rows = df[df["method"] == method]
            color = METHOD_COLORS[method]
            for _, run in rows.groupby("seed"):
                run = run.sort_values("n_negative")
                ax.plot(run["n_negative"], run[column], color=color, lw=0.6, alpha=0.4)
            grouped = rows.groupby("n_negative")[column]
            mean = grouped.mean()
            ax.plot(
                mean.index, mean, color=color, marker="o", ms=3, label=METHODS[method]
            )
            if seed_sd:
                sd = grouped.std(ddof=1)
                if sd.notna().any():
                    ax.fill_between(
                        mean.index, mean - sd, mean + sd, color=color, alpha=0.15
                    )
        ax.set_xscale("log")
        ticks = [sizes[0]]
        for n in sizes[1:]:
            if n >= 1.3 * ticks[-1]:  # skip labels that would overlap (10K)
                ticks.append(n)
        ax.set_xticks(ticks, [size_label(n) for n in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Irrelevant samples")
        ax.set_ylabel(label)
    axes[0].plot(
        sizes,
        nearest_neighbor_accuracy(sizes, dataset_seed),
        color=INK_MUTED,
        ls="--",
        lw=0.8,
        label="1-NN",
    )
    if not seed_sd:
        axes[0].set_ylim(-0.03, 1.03)
    axes[0].legend()
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    save(fig, outfile)
    return fig


def plot_boundaries(
    models: dict[str, NanoTabICLv2],
    outfile: Path,
    sizes=(1024, 15000),
    dataset_seed: int = 0,
    resolution: int = 150,
) -> None:
    """Decision boundaries: one row per method in `models`, one column per size.

    Every panel of a column shows the same table, so the methods are compared
    on the same points, limits and grid.
    """
    panels = [(method, n) for method in models for n in sizes]
    # One table object per panel, so each panel can find its own model.
    tables = [needle_table(n, dataset_seed) for _, n in panels]
    boundaries = {
        id(table): DecisionBoundary(
            NanoTabICLv2Classifier(models[method]), resolution=resolution
        )
        for table, (method, _) in zip(tables, panels, strict=True)
    }

    def boundary(ax, sample, view):
        boundaries[id(sample)](ax, sample, view)

    look: dict[RcKeyType, Any] = {
        **RC_PARAMS,
        "axes.titleweight": "normal",  # Computer Modern has no bold
        "axes.titlelocation": "center",
        "axes.grid": False,
    }
    show(
        tables,
        outfile,
        overlays=[boundary, mark_anchor],
        titles=[f"{METHODS[m]}, {size_label(n)} negatives" for m, n in panels],
        ncols=len(sizes),
        panel_size=TEXT_WIDTH_IN / len(sizes),
        # All rows: the default 400 would almost always drop the anchor.
        max_points=max(len(t.X_train) + len(t.X_test) for t in tables),
        subtitles=False,
        rc=look,
    )
    print(f"Wrote {outfile}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path, help="results/needle.csv")
    parser.add_argument(
        "--runs", type=Path, nargs="*", default=[], help="one run per method"
    )
    parser.add_argument("--step", type=int, help="default: the last step")
    parser.add_argument(
        "--weights", default="model", help="weights file of --runs at that step"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    step = final_step(df, args.step)
    # Check everything before writing anything.
    models, seeds = {}, set()
    for run_dir in args.runs:
        model, method, seed = load_run(run_dir, args.device)
        run_step = load_model(model, run_dir, args.weights)
        if run_step != step:
            # Boundaries and curves must show the same weights.
            raise SystemExit(
                f"{run_dir}/{args.weights}.pt is from step {run_step}, the curves "
                f"show step {step}; pass --weights for that step"
            )
        if method in models:
            raise SystemExit(f"two runs of {method}; pass one run per method")
        models[method], seeds = model, seeds | {seed}
    if len(seeds) > 1:
        raise SystemExit(f"the runs have different seeds {sorted(seeds)}")
    plot_curves(df, args.out / "needle.pdf", step)
    if models:
        at_step = df[df["step"] == step]
        # Same order as the curves' legend.
        models = {m: models[m] for m in METHODS if m in models}
        plot_boundaries(
            models,
            args.out / "needle_boundaries.pdf",
            dataset_seed=one_dataset_seed(at_step),
        )


if __name__ == "__main__":
    main()
