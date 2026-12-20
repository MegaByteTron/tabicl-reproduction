from itertools import product

import ms2_statistics as stats
import needle
import numpy as np
import pandas as pd
import pytest
from ms2_analysis import COMPARISONS, FINAL_STEP, STEPS, Validation
from ms2_report import build_report, latex_cell, write_latex

from tabicl_reproduction.data.needle import SIZES


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.setattr(stats, "TABPFN_VAL_DATASETS", {"first": 31, "second": 42})
    models = ("full", *COMPARISONS)
    rows = []
    for model, seed, step, table_id, split in product(
        models, (42, 43, 45), STEPS, ("31", "42"), (0, 1)
    ):
        if seed == 45 and model != "full":
            continue
        if model == "no_qassmax" and seed == 42 and step == STEPS[0]:
            continue
        loss = {"31": 0.3, "42": 0.6}[table_id] + split * 0.2
        loss += {42: 0.0, 43: 0.2, 45: 2.0}[seed]
        auc = 0.7 + 0.1 * split
        if model != "full":
            loss += {"31": 0.2, "42": -0.2 if seed == 42 else 0.0}[table_id]
            auc -= 0.1
        rows.append((model, seed, step, table_id, split, loss, auc))
    columns = [
        "model",
        "seed",
        "checkpoint_step",
        "table_id",
        "split_seed",
        "log_loss",
        "roc_auc",
    ]
    references = [
        (
            method,
            None,
            None,
            table_id,
            split,
            0.2 + ((i + 1) * 0.05 if table_id == "31" else 0),
            0.5,
        )
        for (i, method), table_id, split in product(
            enumerate(stats.BASELINES), ("31", "42"), (0, 1)
        )
    ]
    return Validation(
        pd.DataFrame(rows, columns=columns),
        pd.DataFrame(references, columns=columns),
        pd.DataFrame(),
        {
            "mode": "exploratory",
            "requested_experiment": "both",
            "benchmark": {
                "complete": False,
                "matched_seeds": {"no_target_embedding": [42, 43], "no_qassmax": [43]},
            },
            "needle": {
                "status": "absent",
                "complete": False,
                "rows": 0,
                "matched_seeds": [],
            },
        },
    )


def test_aggregation_and_sample_sd(benchmark):
    report = stats.benchmark_summaries(benchmark, normalize=True)
    full = report.tables["run_metrics"].query(
        'comparison == "no_target_embedding" and model == "full" and metric == "log_loss"'
    )
    assert set(full["seed"]) == {42, 43}
    assert set(full["checkpoint_step"]) == set(STEPS)
    assert set(full["n_datasets"]) == {2}
    assert full.loc[full["seed"].eq(42), "value"].tolist() == pytest.approx(
        [0.55] * len(STEPS)
    )
    assert full.loc[full["seed"].eq(43), "value"].tolist() == pytest.approx(
        [0.75] * len(STEPS)
    )

    curves = report.tables["learning_curves"].query(
        'model == "full" and metric == "log_loss"'
    )
    primary = curves[curves["comparison"].eq(COMPARISONS[0])]
    secondary = curves[curves["comparison"].eq(COMPARISONS[1])]
    assert primary["mean"].tolist() == pytest.approx([0.65] * len(STEPS))
    assert primary["sd"].tolist() == pytest.approx([np.sqrt(0.02)] * len(STEPS))
    assert set(primary["n_seeds"]) == {2}
    assert set(secondary["n_seeds"]) == {1}
    assert secondary["sd"].isna().all()


def test_normalization_is_shared_and_excludes_zero_ranges(benchmark):
    report = stats.benchmark_summaries(benchmark, normalize=True)
    ranges = report.tables["normalization_ranges"].set_index("table_id")
    assert ranges.loc["42", "status"] == "zero_range"
    assert ranges.loc["31", "range"] == pytest.approx(0.15)
    run = report.tables["run_metrics"].query(
        'comparison == "no_target_embedding" and model == "full" and metric == "normalized_log_loss"'
    )
    assert set(run["n_datasets"]) == {1}
    assert run.loc[run["seed"].eq(43), "value"].min() == pytest.approx(
        (0.6 - 0.25) / 0.15
    )
    assert run["value"].max() > 1
    assert set(
        report.tables["baseline_references"].query('metric == "normalized_log_loss"')[
            "n_datasets"
        ]
    ) == {1}
    reference = stats.split_means(benchmark.baselines, ["model"])
    ranges = stats.baseline_ranges(reference, pd.Index(["31", "42", "99"]))
    score = pd.DataFrame(
        {"model": ["full"], "table_id": ["31"], "log_loss": [0.1], "roc_auc": [0.8]}
    )
    normalized = stats.metric_rows(score, ["model"], ranges)
    assert normalized.query('metric == "normalized_log_loss"')["value"].item() < 0
    assert ranges.set_index("table_id").loc["99", "status"] == "missing_reference"


def test_missing_baseline_split_does_not_block_exploratory_raw_metrics(benchmark):
    baseline = benchmark.baselines.iloc[0]["model"]
    benchmark.baselines = benchmark.baselines.iloc[1:]
    tables = stats.benchmark_summaries(benchmark, normalize=True).tables
    assert baseline not in set(tables["baseline_references"]["model"])
    assert (
        tables["normalization_ranges"].set_index("table_id").loc["31", "status"]
        == "missing_reference"
    )
    curves = tables["learning_curves"]
    assert set(curves.loc[curves["metric"].eq("log_loss"), "n_datasets"]) == {2}
    assert set(curves.loc[curves["metric"].eq(stats.NORMALIZED), "n_datasets"]) == {0}


def test_final_paired_effects_win_rates_and_examples(benchmark):
    tables = stats.benchmark_summaries(benchmark, normalize=False).tables
    effects = tables["seed_effects"].query('comparison == "no_target_embedding"')
    logloss = effects.query('metric == "log_loss"').sort_values("seed")
    assert logloss[["wins", "ties", "losses"]].to_numpy().tolist() == [
        [1, 0, 1],
        [1, 1, 0],
    ]
    assert logloss["win_rate"].tolist() == [0.5, 0.5]
    assert logloss["mean_effect"].tolist() == pytest.approx([0, 0.1])
    auc = effects.query('metric == "roc_auc"')
    assert auc["mean_effect"].tolist() == pytest.approx([0.1, 0.1])
    assert auc["win_rate"].tolist() == [1, 1]
    spread = (
        tables["seed_effect_summary"]
        .query('comparison == "no_target_embedding" and metric == "log_loss"')
        .iloc[0]
    )
    assert spread["mean_win_rate"] == 0.5
    assert spread["sd_win_rate"] == 0
    assert not spread["all_seeds_same_direction"]
    assert not spread["sign_reversal"]
    examples = tables["log_loss_examples"].query('comparison == "no_target_embedding"')
    assert examples["table_id"].tolist() == ["31", "42"]
    test = tables["wilcoxon"].iloc[0]
    assert test["n_datasets"] == 2
    assert test["n_seeds"] == 2
    assert test["median_effect"] == pytest.approx(0.05)
    assert test["inference_scope"] == "exploratory_conditional"


def test_ties_all_zero_reversals_and_conditional_scope():
    tied = pd.Series([1.0, 1.0, -1.0, 0.0])
    once = stats.wilcoxon_result(tied, 1, "exploratory")
    assert once == stats.wilcoxon_result(tied, 1, "exploratory")
    assert once["statistic"] == 2
    assert once["p_value"] == 1
    assert once["n_nonzero"] == 3
    zeros = stats.wilcoxon_result(pd.Series([0, 1e-14, -1e-14]), 2, "final")
    assert (zeros["test_status"], zeros["statistic"], zeros["p_value"]) == (
        "all_zero",
        0,
        1,
    )
    assert zeros["inference_scope"] == "final_conditional"
    assert (
        stats.wilcoxon_result(tied, 1, "final")["inference_scope"]
        == "exploratory_conditional"
    )
    raw = pd.DataFrame({"dataset": ["31"] * 3, "effect": [-0.1, 1e-14, 0.1]})
    spread = stats.summarize_effects(raw, ["dataset"]).assign(n_seeds=3)
    directions = stats.add_direction(spread).iloc[0]
    assert (directions["wins"], directions["ties"], directions["losses"]) == (1, 1, 1)
    assert directions["sign_reversal"]


def test_rejects_undefined_metrics_and_does_not_substitute_checkpoint(benchmark):
    paired = benchmark.paired_scores(COMPARISONS[0])
    keys = ["model", "seed", "checkpoint_step"]
    paired.loc[paired.index[0], "roc_auc"] = np.nan
    with pytest.raises(ValueError, match="defined and finite"):
        stats.split_means(paired, keys)
    early = benchmark.paired_scores(COMPARISONS[0]).query(
        "checkpoint_step < @FINAL_STEP"
    )
    with pytest.raises(ValueError, match=f"step {FINAL_STEP}"):
        stats.effect_rows(stats.split_means(early, keys), COMPARISONS[0])


def add_needle(benchmark):
    rows = [
        (
            method,
            seed,
            FINAL_STEP,
            0,
            size,
            size + 1,
            {42: 0.8, 43: 0.6}[seed] if method == "full" else 0.4,
            0.3 if method == "full" else 0.5,
        )
        for method, seed, size in product(("full", "no_qassmax"), (42, 43), SIZES)
    ]
    benchmark.needle = pd.DataFrame(
        rows,
        columns=[
            "method",
            "seed",
            "step",
            "dataset_seed",
            "n_negative",
            "n_train",
            "accuracy",
            "attention_entropy",
        ],
    )
    benchmark.manifest["needle"] = {
        "status": "complete",
        "complete": True,
        "matched_seeds": [42, 43],
        "rows": len(rows),
    }


def test_needle_uses_matched_seed_sd_and_signed_accuracy_and_entropy(benchmark):
    assert stats.needle_summaries(benchmark) == {}
    add_needle(benchmark)
    tables = stats.needle_summaries(benchmark)
    summaries = tables["needle_summary"].query(
        'method == "full" and metric == "accuracy"'
    )
    assert summaries["mean"].tolist() == pytest.approx([0.7] * len(SIZES))
    assert summaries["sd"].tolist() == pytest.approx([np.sqrt(0.02)] * len(SIZES))
    effects = tables["needle_effect_summary"]
    assert effects.query('metric == "accuracy"')["mean"].tolist() == pytest.approx(
        [0.3] * len(SIZES)
    )
    assert effects.query('metric == "attention_entropy"')[
        "mean"
    ].tolist() == pytest.approx([-0.2] * len(SIZES))


def test_figure_files_and_independent_final_gates(benchmark, tmp_path, monkeypatch):
    exploratory = tmp_path / "exploratory"
    exploratory.mkdir()
    status = build_report(benchmark, exploratory, approve_normalization=False)
    assert status["benchmark"]["normalization"] == "provisional"
    assert status["needle"]["status"] == "absent"
    assert {f.name for f in (exploratory / "figures").glob("*.pdf")} == {
        "benchmark_learning.pdf",
        "benchmark_final.pdf",
    }
    for file in (exploratory / "figures").glob("*.pdf"):
        assert file.read_bytes().startswith(b"%PDF-")
        assert b"/FontFile2" in file.read_bytes()

    benchmark.manifest["mode"] = "final"
    withheld = tmp_path / "withheld"
    withheld.mkdir()
    assert (
        build_report(benchmark, withheld, approve_normalization=True)["benchmark"][
            "status"
        ]
        == "incomplete"
    )
    assert not (withheld / "figures").exists()

    benchmark.manifest["benchmark"]["complete"] = True
    raw = tmp_path / "final_raw"
    raw.mkdir()
    status = build_report(benchmark, raw, approve_normalization=False)
    assert status["benchmark"]["normalization"] == "disabled"
    assert not (raw / "tables/normalization_ranges.csv").exists()
    assert set(pd.read_csv(raw / "tables/learning_curves.csv")["metric"]) == set(
        stats.RAW_METRICS
    )
    approved = tmp_path / "final_approved"
    approved.mkdir()
    status = build_report(benchmark, approved, approve_normalization=True)
    assert status["benchmark"]["normalization"] == "approved"
    assert (approved / "tables/normalization_ranges.csv").is_file()
    assert status["needle"]["status"] == "absent"

    add_needle(benchmark)
    benchmark.manifest["benchmark"]["complete"] = False
    monkeypatch.setattr(
        needle,
        "nearest_neighbor_accuracy",
        lambda sizes, dataset_seed: [0.4] * len(sizes),
    )
    needle_only = tmp_path / "needle"
    needle_only.mkdir()
    status = build_report(benchmark, needle_only, approve_normalization=False)
    assert status["needle"]["status"] == "generated"
    assert (
        (needle_only / "figures/needle_uncertainty.pdf")
        .read_bytes()
        .startswith(b"%PDF-")
    )
    assert not (needle_only / "figures/benchmark_learning.pdf").exists()


def test_latex_table_escapes_text_and_uses_valid_rows(tmp_path):
    path = tmp_path / "examples.tex"
    frame = pd.DataFrame(
        [
            {
                "mode": "exploratory",
                "comparison": "no_target_embedding",
                "dataset": "a&b_#%",
                "favors": "full",
                "mean_effect": 0.123,
                "sd_effect": np.nan,
            }
        ]
    )
    write_latex(pd.concat([frame] * 19, ignore_index=True), "log_loss_examples", path)
    source = path.read_text()
    assert r"\begin{longtable}" in source
    assert r"\endhead" in source and r"\end{longtable}" in source
    assert r"a\&b\_\allowbreak{}\#\%" in source
    assert r"0.123 & \textemdash{} \\" in source
    assert latex_cell("a\\{") == r"a\textbackslash{}\{"
