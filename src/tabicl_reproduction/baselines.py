"""Simple baselines, fitted from scratch on every table.

Our model must beat these on prior tables (Milestone 1). Every baseline uses
scikit-learn defaults without tuning; k-NN and logistic regression get
standardized features, because they depend on feature scale.

From the repo root, after `uv run python -m tabicl_reproduction.prior_val`:

    uv run python -m tabicl_reproduction.baselines --limit 20   # quick test
    uv run python -m tabicl_reproduction.baselines              # full run
    uv run python -m tabicl_reproduction.baselines --summary    # summary only

Use `--source tabpfn_val` to run both OpenML splits without the saved prior.

The full run scores tabpfn_val (2 splits) and the saved prior tables, writes
results/<baseline>.csv, then prints the summary and saves results/summary.txt.
"""

import argparse
import itertools
import json
import logging
import time
import warnings
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from tabicl_reproduction.data import BENCHMARKS, OpenMLDataset, TableSample, load_data
from tabicl_reproduction.data.loader import default_data_dir
from tabicl_reproduction.prior_val import N_TABLES
from tabicl_reproduction.results import (
    METRICS,
    ResultsWriter,
    load_results,
    make_table_id,
)

log = logging.getLogger(__name__)

# Each entry makes a new, unfitted model (anything with fit and predict_proba).
BASELINES: dict[str, Callable[[], Any]] = {
    "knn": KNeighborsClassifier,
    "logistic_regression": lambda: LogisticRegression(random_state=0),
    "random_forest": lambda: RandomForestClassifier(random_state=0),
    "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(random_state=0),
}
SCALED_BASELINES = {"knn", "logistic_regression"}


def _with_preprocessing(model: Any, table: TableSample, *, scale: bool) -> Any:
    if not table.categorical_features:
        return make_pipeline(StandardScaler(), model) if scale else model

    # Reserve the missing level even on splits with no missing training rows.
    # Every other level must come from the training rows.
    categories = [
        sorted(set(table.X_train[:, column].tolist()) | {missing_code})
        for column, missing_code in table.categorical_features
    ]
    encoder = OneHotEncoder(
        categories=categories, handle_unknown="ignore", sparse_output=False
    )
    preprocessor = ColumnTransformer(
        [
            (
                "categorical",
                encoder,
                [column for column, _ in table.categorical_features],
            )
        ],
        remainder=StandardScaler() if scale else "passthrough",
    )
    return make_pipeline(preprocessor, model)


def run_baselines(
    tables: Iterable[TableSample],
    out_dir: str | Path,
    *,
    source: str,
    split_seed: int = 0,
    data_version: str | None = None,
    baselines: dict[str, Callable[[], Any]] = BASELINES,
) -> int:
    """Fit a new model of each baseline on every table and save its scores.

    Writes one CSV per baseline, out_dir/<name>.csv, with one row per table.
    Returns the number of models that raised during fit or prediction.
    """
    writers = {
        name: ResultsWriter(Path(out_dir) / f"{name}.csv", model=name)
        for name in baselines
    }
    failures = 0
    for table in tables:
        table_id = make_table_id(source, table.dataset_id)
        info = {
            "source": source,
            "table_id": table_id,
            "split_seed": split_seed,
            "data_version": data_version,
        }

        # Checked up front: with one class, only logistic regression raises;
        # the others would return a meaningless "perfect" score.
        if table.y_train.max() < 1:
            reason = "fewer than 2 classes in training"
            log.warning("Skipping %s %s: %s", source, table_id, reason)
            for writer in writers.values():
                writer.skip(table, reason, **info)
            continue

        X_train, y_train, X_test = (
            t.numpy() for t in (table.X_train, table.y_train, table.X_test)
        )
        for name, make_model in baselines.items():
            start = time.perf_counter()
            # Keep results validation outside the fit/predict error handler.
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    model = _with_preprocessing(
                        make_model(), table, scale=name in SCALED_BASELINES
                    )
                    proba = model.fit(X_train, y_train).predict_proba(X_test)
            except Exception as error:
                failures += 1
                log.warning(
                    "%s failed on %s %s (split %s): %r",
                    name,
                    source,
                    table_id,
                    split_seed,
                    error,
                )
                writers[name].skip(table, f"{type(error).__name__}: {error}", **info)
                continue
            writers[name].add(table, proba, time_s=time.perf_counter() - start, **info)
    return failures


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each metric per model and source.

    Only tables that every model scored are counted, so all models are
    compared on the same tables. NaN metrics (e.g. ROC AUC with one class in
    the test rows) are left out of the mean. df comes from results.load_results().
    """
    ok = df[df["status"] == "ok"]
    # A model at one seed and checkpoint is one "run"; dropna=False keeps the
    # baselines, which have an empty seed and checkpoint_step.
    run = ok.groupby(["model", "seed", "checkpoint_step"], dropna=False).ngroup()
    ok = ok.assign(run=run)
    # Per source, keep only the tables that every run scored.
    key = ["source", "table_id", "split_seed"]
    runs_per_table = ok.groupby(key)["run"].transform("nunique")
    runs_per_source = ok.groupby("source")["run"].transform("nunique")
    common = ok[runs_per_table == runs_per_source]
    if common.duplicated(["run", *key]).any():
        raise ValueError("A model has two rows for the same table; check the CSVs")

    # dropna=False: baselines have an empty seed and checkpoint_step, which
    # pandas would otherwise drop from the groups.
    groups = common.groupby(
        ["model", "seed", "checkpoint_step", "source"], dropna=False
    )
    summary = groups[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "n_tables", groups.size())
    # Whole numbers, so summary.txt shows 42, not 42.000.
    summary = summary.reset_index()
    return summary.astype({"seed": "Int64", "checkpoint_step": "Int64"})


def result_tables(
    limit: int | None = None,
    *,
    source: str = "all",
) -> Iterator[tuple[dict[str, Any], Iterable[TableSample]]]:
    """The tables every model is scored on: tabpfn_val (2 splits), then prior_val.

    Yields (info, tables) per source and split. info has the source, split_seed
    and data_version for the results CSV; tables shows a progress bar.
    """
    prior = None
    if source == "all":
        prior_dir = default_data_dir() / "prior_val"
        if not (prior_dir / "meta.json").exists():
            raise SystemExit(
                f"No complete prior tables in {prior_dir}; delete the folder if it "
                "exists and run: python -m tabicl_reproduction.prior_val"
            )
        meta = json.loads((prior_dir / "meta.json").read_text())
        if limit is None and meta["n_tables"] != N_TABLES:
            raise SystemExit(
                f"{prior_dir} has {meta['n_tables']} tables, the full run needs "
                f"{N_TABLES}; delete it and run: python -m tabicl_reproduction.prior_val"
            )
        prior = ("prior_val", 0, meta["n_tables"], meta["version"])

    # Download every OpenML dataset first, so a failure shows up right away
    # instead of after the long prior_val part.
    datasets = dict(itertools.islice(BENCHMARKS["tabpfn_val"].items(), limit))
    failures = OpenMLDataset(datasets, default_data_dir()).download_all()
    if failures:
        raise SystemExit(f"Could not download: {failures}")

    runs = [("tabpfn_val", s, len(datasets), None) for s in (0, 1)]
    if prior is not None:
        runs.append(prior)
    for source, split_seed, n_tables, data_version in runs:
        # prior_val tables have one fixed split; OpenML tables get split_seed.
        kwargs: dict[str, Any] = (
            {"split_seed": split_seed} if source == "tabpfn_val" else {}
        )
        n = min(n_tables, limit or n_tables)
        tables = itertools.islice(load_data(source, **kwargs), n)
        info = {
            "source": source,
            "split_seed": split_seed,
            "data_version": data_version,
        }
        yield info, tqdm(tables, total=n, desc=f"{source} {split_seed}")


def run_all(out: Path, limit: int | None = None, *, source: str = "all") -> int:
    """Run all baselines and return the number of OpenML fit or predict failures."""
    if any(out.glob("*.csv")):
        # The writers append, so a second run would add duplicate rows.
        raise SystemExit(f"{out}/ already has results; move or delete them first")
    failures = 0
    for info, tables in result_tables(limit, source=source):
        failed = run_baselines(tables, out, **info)
        if info["source"] == "tabpfn_val":
            failures += failed
    return failures


def write_summary(out: Path) -> None:
    """Print the summary of every results CSV in out and save out/summary.txt."""
    try:
        summary = summarize(load_results(out / "*.csv"))
    except FileNotFoundError as error:
        raise SystemExit(error) from None
    if summary.empty:
        raise SystemExit("No table was scored by every model")
    text = summary.to_string(index=False, float_format="%.3f")
    # .txt, not .csv: the folder's *.csv files must all be result files.
    (out / "summary.txt").write_text(text + "\n")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and summarize the baselines.")
    parser.add_argument("--source", choices=("all", "tabpfn_val"), default="all")
    parser.add_argument("--limit", type=int, help="tables per source, quick test")
    parser.add_argument(
        "--out", type=Path, help="default: results/ (results_test/ with --limit)"
    )
    parser.add_argument("--summary", action="store_true", help="only print summary")
    args = parser.parse_args()
    out = args.out or Path("results_test" if args.limit else "results")

    failures = 0
    if not args.summary:
        # On these small tables, extra threads only wait on each other:
        # one thread is ~7x faster here, with identical results.
        with threadpool_limits(1):
            failures = run_all(out, args.limit, source=args.source)
    write_summary(out)
    if failures:
        raise SystemExit(
            f"{failures} OpenML baseline failures. See skipped rows in {out}."
        )


if __name__ == "__main__":
    logging.basicConfig(format="%(message)s")
    main()
