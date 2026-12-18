import math
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from tabicl_reproduction import baselines
from tabicl_reproduction.baselines import (
    BASELINES,
    _with_preprocessing,
    run_all,
    run_baselines,
    summarize,
)
from tabicl_reproduction.data import BENCHMARKS, TableSample
from tabicl_reproduction.data.openml_tables import _write_parquet
from tabicl_reproduction.prior_val import save_prior_tables
from tabicl_reproduction.results import COLUMNS, load_results


def make_table(dataset_id, n_classes=3, n_train=30, n_test=10):
    """Easy table: the class is the rounded first feature, plus noise."""
    y_train = torch.arange(n_train) % n_classes
    y_test = torch.arange(n_test) % n_classes
    X_train = torch.randn(n_train, 4) * 0.1
    X_test = torch.randn(n_test, 4) * 0.1
    X_train[:, 0] += y_train
    X_test[:, 0] += y_test
    return TableSample(X_train, y_train, X_test, y_test, dataset_id=dataset_id)


def test_every_baseline_on_every_table(tmp_path):
    tables = [make_table(0), make_table(1, n_classes=1), make_table(2, n_classes=2)]
    run_baselines(tables, tmp_path, source="prior_val", data_version="v1")

    df = load_results(tmp_path / "*.csv")
    assert sorted(df["model"].unique()) == sorted(BASELINES)
    for _, rows in df.groupby("model"):
        assert list(rows["table_id"]) == ["prior_0000", "prior_0001", "prior_0002"]
        assert list(rows["status"]) == ["ok", "skipped", "ok"]
    skipped = df[df["status"] == "skipped"]
    assert set(skipped["error"]) == {"fewer than 2 classes in training"}
    assert (df["data_version"] == "v1").all()


def test_openml_table_ids_and_split_seed(tmp_path):
    run_baselines([make_table(31)], tmp_path, source="tabpfn_val", split_seed=1)
    df = load_results(tmp_path / "*.csv")
    assert set(df["table_id"]) == {"31"} and set(df["split_seed"]) == {1}


class Broken:
    def fit(self, X, y):
        raise RuntimeError("cannot fit")


class WrongShape:
    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return np.ones((len(X), 1))  # one column too few


def test_failing_model_is_skipped(tmp_path):
    failures = run_baselines(
        [make_table(0)], tmp_path, source="prior_val", baselines={"broken": Broken}
    )
    assert failures == 1
    row = load_results(tmp_path / "broken.csv").iloc[0]
    assert row["status"] == "skipped" and row["error"] == "RuntimeError: cannot fit"


def test_bug_in_our_code_is_not_hidden(tmp_path):
    with pytest.raises(ValueError, match="proba must have shape"):
        run_baselines(
            [make_table(0)], tmp_path, source="prior_val", baselines={"w": WrongShape}
        )


def row(
    model,
    table_id,
    roc_auc=0.5,
    step=math.nan,
    source="tabpfn_val",
    ok=True,
    seed=math.nan,
):
    return dict.fromkeys(COLUMNS, math.nan) | {
        "model": model,
        "source": source,
        "table_id": table_id,
        "split_seed": 0,
        "checkpoint_step": step,
        "seed": seed,
        "roc_auc": roc_auc if ok else math.nan,
        "status": "ok" if ok else "skipped",
    }


def n_tables(rows):
    summary = summarize(pd.DataFrame(rows))
    keys = summary["model"] + "/" + summary["source"]
    return dict(zip(keys, summary["n_tables"], strict=True))


@pytest.mark.parametrize("skipper", ["rf", "ours"])
def test_summary_counts_only_tables_every_model_scored(skipper):
    rows = [
        row("rf", "31", 0.8),
        row("rf", "40", 0.6, ok=skipper != "rf"),
        row("ours", "31", 0.9, step=1000),
        row("ours", "40", 0.7, step=1000, ok=skipper != "ours"),
    ]
    assert n_tables(rows) == {"ours/tabpfn_val": 1, "rf/tabpfn_val": 1}
    summary = summarize(pd.DataFrame(rows)).set_index("model")
    assert summary.loc["rf", "roc_auc_mean"] == 0.8  # table 40 left out
    assert summary.loc["ours", "roc_auc_mean"] == 0.9


def test_summary_with_baselines_only():
    # No checkpoint at all: one baseline skipped table 40.
    rows = [
        row("rf", "31"),
        row("rf", "40", ok=False),
        row("knn", "31"),
        row("knn", "40"),
    ]
    assert n_tables(rows) == {"knn/tabpfn_val": 1, "rf/tabpfn_val": 1}


def test_summary_per_source():
    # Our model only has OpenML results (e.g. a test run): prior rows stay.
    rows = [
        row("rf", "prior_0000", source="prior_val"),
        row("rf", "31"),
        row("ours", "31", step=1000),
    ]
    assert n_tables(rows) == {
        "rf/prior_val": 1,
        "rf/tabpfn_val": 1,
        "ours/tabpfn_val": 1,
    }


def test_summary_ignores_a_run_without_any_scored_table():
    rows = [row("rf", "31"), row("ours", "31", step=1000, ok=False)]
    assert n_tables(rows) == {"rf/tabpfn_val": 1}


def test_summary_with_checkpoints_and_nan():
    rows = [
        row("rf", "31", 0.8),
        row("rf", "40", math.nan),  # e.g. one class in the test rows
        row("ours", "31", 0.9, step=1000),
        row("ours", "40", 0.7, step=1000),
        row("ours", "31", 0.95, step=2000),
        row("ours", "40", 0.75, step=2000),
    ]
    summary = summarize(pd.DataFrame(rows))
    assert list(summary["n_tables"]) == [2, 2, 2]  # each checkpoint on its own
    assert list(summary["roc_auc_mean"]) == pytest.approx([0.8, 0.85, 0.8])


def test_summary_keeps_seeds_apart():
    rows = [
        row("rf", "31", 0.8),  # a baseline: no seed, no step
        row("full", "31", 0.9, step=1000, seed=42),
        row("full", "31", 0.7, step=1000, seed=43),
    ]
    summary = summarize(pd.DataFrame(rows)).set_index(["model", "seed"])
    assert summary.loc[("full", 42), "roc_auc_mean"] == 0.9
    assert summary.loc[("full", 43), "roc_auc_mean"] == 0.7
    assert summary.loc["rf", "roc_auc_mean"].tolist() == [0.8]
    assert str(summary["checkpoint_step"].dtype) == "Int64"  # prints as 1000


def test_summary_refuses_duplicate_rows():
    rows = [row("rf", "31"), row("rf", "31")]
    with pytest.raises(ValueError, match="two rows for the same table"):
        summarize(pd.DataFrame(rows))


def test_full_run_refuses_a_small_test_set(tmp_path, monkeypatch):
    monkeypatch.setenv("TABICL_DATASETS_DIR", str(tmp_path))
    save_prior_tables(tmp_path / "prior_val", n_tables=2)
    with pytest.raises(SystemExit, match="has 2 tables, the full run needs 1600"):
        run_all(tmp_path / "results")


@pytest.mark.parametrize("scale", [False, True])
def test_preprocessing_keeps_missing_and_unseen_distinct(scale):
    table = TableSample(
        torch.tensor([[10, 4], [20, 7], [30, 4], [40, 7.0]]),
        torch.tensor([0, 1, 0, 1]),
        torch.tensor([[20, -1], [1e6, -2.0]]),
        torch.tensor([0, 1]),
        categorical_features=((1, -1),),
    )
    pipeline = _with_preprocessing(
        BASELINES["logistic_regression"](), table, scale=scale
    )
    pipeline.fit(table.X_train.numpy(), table.y_train.numpy())
    prep = pipeline[0]
    np.testing.assert_array_equal(
        prep.named_transformers_["categorical"].categories_[0], [-1, 4, 7]
    )
    transformed_train = prep.transform(table.X_train.numpy())
    transformed_test = prep.transform(table.X_test.numpy())
    np.testing.assert_array_equal(transformed_test[:, :3], [[1, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(
        transformed_train[:, :3], [[0, 1, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1]]
    )
    if scale:
        assert prep.named_transformers_["remainder"].mean_.tolist() == [25]
        assert transformed_train[:, 3].mean() == pytest.approx(0, abs=1e-7)
    else:
        np.testing.assert_array_equal(transformed_train[:, 3], [10, 20, 30, 40])


@pytest.mark.parametrize(
    "name", ["knn", "logistic_regression", "random_forest", "hist_gradient_boosting"]
)
def test_prior_estimator_keeps_legacy_preprocessing(name):
    model = BASELINES[name]()
    pipeline = _with_preprocessing(
        model,
        make_table(1),
        scale=name
        in {
            "knn",
            "logistic_regression",
        },
    )
    if name in {"knn", "logistic_regression"}:
        assert isinstance(pipeline[0], StandardScaler)
        assert pipeline[1] is model
    else:
        assert pipeline is model


@pytest.fixture
def openml_cli(tmp_path, monkeypatch):
    root = tmp_path / "data"
    folder = root / "mixed"
    folder.mkdir(parents=True)
    _write_parquet(
        pd.DataFrame({"n": range(40), "c": [4, 7, None, 4] * 10}),
        folder / "features.parquet",
        categorical_columns=["c"],
    )
    pd.DataFrame({"target": [0, 0, 1, 1] * 10}).to_parquet(folder / "target.parquet")
    monkeypatch.setitem(BENCHMARKS, "tabpfn_val", {"mixed": 31})
    monkeypatch.setenv("TABICL_DATASETS_DIR", str(root))
    out = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        ["baselines", "--source", "tabpfn_val", "--limit", "1", "--out", str(out)],
    )
    return out


def test_tabpfn_only_cli_preserves_results_and_fits_dense_histogram_model(
    openml_cli, monkeypatch
):
    fitted_shapes = []

    class DenseHistGradientBoosting(HistGradientBoostingClassifier):
        def fit(self, X, y, **kwargs):
            assert isinstance(X, np.ndarray)
            fitted_shapes.append(X.shape)
            return super().fit(X, y, **kwargs)

    monkeypatch.setitem(BASELINES, "hist_gradient_boosting", DenseHistGradientBoosting)
    baselines.main()
    rows = load_results(openml_cli / "*.csv")
    assert fitted_shapes == [(32, 4), (32, 4)]
    assert list(rows.columns) == list(COLUMNS)
    assert set(rows["model"]) == set(BASELINES)
    assert set(rows["source"]) == {"tabpfn_val"}
    assert set(rows["table_id"]) == {"31"}
    assert set(rows["status"]) == {"ok"}
    assert set(rows["n_features"]) == {2}
    for _, model_rows in rows.groupby("model"):
        assert model_rows["split_seed"].tolist() == [0, 1]
    assert (openml_cli / "summary.txt").is_file()


def test_tabpfn_only_cli_reports_model_failures(openml_cli, monkeypatch, caplog):
    monkeypatch.setitem(BASELINES, "hist_gradient_boosting", Broken)
    with pytest.raises(SystemExit, match="2 OpenML baseline failures"):
        baselines.main()
    rows = load_results(openml_cli / "hist_gradient_boosting.csv")
    assert rows["status"].tolist() == ["skipped", "skipped"]
    assert rows["error"].tolist() == ["RuntimeError: cannot fit"] * 2
    assert "tabpfn_val 31 (split 1)" in caplog.text
