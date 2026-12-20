import csv
import hashlib
import json
import sys
from itertools import product

import ms2_analysis as ms2
import pytest
import torch


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture(autouse=True)
def small_registry(monkeypatch):
    monkeypatch.setattr(ms2, "TABPFN_VAL_DATASETS", {"first": 31, "second": 42})


def result_rows(method="full", seed=43, step=1000):
    return [
        {
            "model": method,
            "source": "tabpfn_val",
            "table_id": dataset,
            "split_seed": split,
            "seed": seed,
            "checkpoint_step": step,
            "n_train": 20,
            "n_test": 5,
            "n_features": 2,
            "n_classes": 2,
            "accuracy": 0.8,
            "balanced_accuracy": 0.8,
            "log_loss": 0.4,
            "roc_auc": 0.9,
            "ece": 0.1,
            "time_s": 0.2,
            "status": "ok",
            "git_commit": "a02c7f6",
        }
        for dataset, split in product((31, 42), (0, 1))
    ]


def score_file(root, method="full", seed=43, step=1000, rows=None):
    if rows is None:
        rows = result_rows(method, seed, step)
    return write_csv(root / f"{method}_seed{seed}_step{step}.csv", rows, ms2.COLUMNS)


def baseline_files(root):
    # Exercise references from before either of the pretraining columns existed.
    columns = [c for c in ms2.COLUMNS if c not in {"seed", "checkpoint_step"}]
    for method in ms2.BASELINES:
        write_csv(root / f"{method}.csv", result_rows(method, None, None), columns)


def test_invalid_csv_structure(tmp_path):
    path = score_file(tmp_path)
    text = path.read_text()
    path.write_text(text.replace("source,", "model,", 1))
    with pytest.raises(ms2.InvalidInput, match="header"):
        ms2.validate([path], [], [])
    path.write_text(text + "full,tabpfn_val\n")
    with pytest.raises(ms2.InvalidInput, match="malformed CSV record"):
        ms2.validate([path], [], [])


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("seed", 44, "disagrees with filename"),
        ("checkpoint_step", 2000, "disagrees with filename"),
        ("model", "no_qassmax", "unexpected model or source"),
        ("source", "prior_val", "unexpected model or source"),
        ("table_id", 99, "unexpected dataset or split"),
        ("split_seed", 2, "unexpected dataset or split"),
        ("status", "skipped", "expected successful rows"),
        ("n_train", 2049, "invalid table dimensions"),
        ("log_loss", "inf", "missing or invalid log_loss"),
        ("roc_auc", "", "missing or invalid roc_auc"),
        ("accuracy", 1.1, "missing or invalid accuracy"),
    ],
)
def test_invalid_score_rows(tmp_path, column, value, message):
    rows = result_rows()
    rows[0][column] = value
    with pytest.raises(ms2.InvalidInput, match=message):
        ms2.validate([score_file(tmp_path, rows=rows)], [], [])


@pytest.mark.parametrize(("seed", "step"), [(41, 1000), (43, 1500)])
def test_unexpected_identity_even_when_filename_and_rows_agree(tmp_path, seed, step):
    path = score_file(tmp_path, seed=seed, step=step)
    with pytest.raises(ms2.InvalidInput, match="unexpected method, seed or checkpoint"):
        ms2.validate([path], [], [])


def test_nested_run_folder_cannot_disagree_with_filename(tmp_path):
    wrong_seed = score_file(tmp_path / "full" / "seed_45")
    with pytest.raises(ms2.InvalidInput, match="seed directory"):
        ms2.validate([wrong_seed], [], [])
    wrong_method = score_file(tmp_path / "unrecognized" / "seed_43")
    with pytest.raises(ms2.InvalidInput, match="method directory"):
        ms2.validate([wrong_method], [], [])


def test_repeated_and_conflicting_artifacts(tmp_path):
    path = score_file(tmp_path)
    with pytest.raises(ms2.InvalidInput, match="duplicate artifact path"):
        ms2.validate([tmp_path, path], [], [])
    copy = score_file(tmp_path / "copy")
    with pytest.raises(ms2.InvalidInput, match="duplicate checkpoint artifact"):
        ms2.validate([path, copy], [], [])
    for replacement in ({}, {"log_loss": 0.9}):
        rows = result_rows()
        score_file(tmp_path, rows=[*rows, rows[0] | replacement])
        with pytest.raises(
            ms2.InvalidInput, match="duplicate or conflicting evaluation key"
        ):
            ms2.validate([path], [], [])


def test_inconsistent_metadata_across_scores_and_references(tmp_path):
    path = score_file(tmp_path)
    rows = result_rows("knn", None, None)
    rows[0]["n_features"] = 6
    baseline = write_csv(tmp_path / "knn.csv", rows, ms2.COLUMNS)
    with pytest.raises(ms2.InvalidInput, match="inconsistent table metadata"):
        ms2.validate([path], [baseline], [])


def test_partial_is_distinct_from_missing_rows_and_missing_run(tmp_path):
    rows = result_rows()[:1]
    score_file(tmp_path / "full" / "seed_43", rows=rows)
    partial = tmp_path / "full_seed43_step2000.csv.partial"
    partial.write_text("unfinished,record")
    result = ms2.validate([tmp_path], [], [], seeds=(43,))
    benchmark = result.manifest["benchmark"]
    full, target, qassmax = benchmark["runs"]
    assert benchmark["scoring_csvs"] == benchmark["evaluation_rows"] == 1
    assert full["status"] == "incomplete"
    assert full["checkpoints"][1000]["missing_keys"] == [
        ("31", 1),
        ("42", 0),
        ("42", 1),
    ]
    assert full["checkpoints"][2000]["status"] == "partial"
    assert full["checkpoints"][10000]["status"] == "missing"
    assert target["status"] == qassmax["status"] == "missing"
    assert "sha256" in full["checkpoints"][2000]
    assert not benchmark["complete"]


def test_finished_csv_wins_over_a_leftover_partial(tmp_path):
    score_file(tmp_path)
    (tmp_path / "full_seed43_step1000.csv.partial").write_text("unfinished,record")
    result = ms2.validate([tmp_path], [], [], seeds=(43,))
    checkpoint = result.manifest["benchmark"]["runs"][0]["checkpoints"][1000]
    assert checkpoint["status"] == "complete"
    assert checkpoint["path"].endswith("full_seed43_step1000.csv")


def test_cohort_is_matched_across_all_steps_and_legacy_baselines_load(tmp_path):
    # Scoring and references can share the existing flat directory.
    baseline_files(tmp_path)
    for method, seed, step in product(ms2.METHODS, (43, 45), ms2.STEPS):
        if (method, seed, step) == ("no_target_embedding", 45, 1000) or (
            method == "no_qassmax" and seed == 45
        ):
            continue
        score_file(tmp_path, method, seed, step)

    result = ms2.validate([tmp_path], [tmp_path], [], seeds=(43, 45))
    benchmark = result.manifest["benchmark"]
    assert benchmark["matched_seeds"] == dict.fromkeys(ms2.COMPARISONS, [43])
    paired = result.paired_scores("no_target_embedding")
    assert set(paired["seed"]) == {43}
    assert set(paired["checkpoint_step"]) == set(ms2.STEPS)
    assert len(paired) == 2 * len(ms2.STEPS) * 4
    assert set(benchmark["baseline_files"]) == set(ms2.BASELINES)
    assert len(benchmark["common_baseline_keys"]) == 4
    assert result.baselines[["seed", "checkpoint_step"]].isna().all().all()
    assert not result.manifest["required_coverage_complete"]
    assert result.manifest["needle"]["status"] == "absent"
    final = ms2.validate([tmp_path], [tmp_path], [], seeds=(43, 45), mode="final")
    with pytest.raises(ms2.InvalidInput, match="final benchmark coverage"):
        final.paired_scores("no_target_embedding")


def needle_rows():
    return [
        {
            "method": method,
            "seed": 43,
            "step": 10000,
            "dataset_seed": 0,
            "n_negative": size,
            "n_train": size + 1,
            "accuracy": 0.55,
            "attention_entropy": 0.7,
        }
        for method, size in product(ms2.NEEDLE_METHODS, ms2.SIZES)
    ]


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("step", 9000, "unexpected needle key"),
        ("method", "no_target_embedding", "unexpected needle key"),
        ("dataset_seed", 1, "unexpected needle key"),
        ("n_negative", 800, "unexpected needle key"),
        ("n_train", 512, "invalid needle n_train"),
        ("accuracy", 0.56, "disagrees with 20 test rows"),
        ("attention_entropy", float("nan"), "invalid needle attention_entropy"),
    ],
)
def test_invalid_needle_panel(tmp_path, column, value, message):
    rows = needle_rows()
    rows[0][column] = value
    path = write_csv(tmp_path / "needle.csv", rows, ms2.NEEDLE_COLUMNS)
    with pytest.raises(ms2.InvalidInput, match=message):
        ms2.validate([], [], [path], seeds=(43,))


def test_needle_entropy_may_round_just_above_one(tmp_path):
    rows = needle_rows()
    rows[0]["attention_entropy"] = 1.0000001
    path = write_csv(tmp_path / "needle.csv", rows, ms2.NEEDLE_COLUMNS)
    ms2.validate([], [], [path], seeds=(43,))
    rows[0]["attention_entropy"] = 1.01
    write_csv(path, rows, ms2.NEEDLE_COLUMNS)
    with pytest.raises(ms2.InvalidInput, match="invalid needle attention_entropy"):
        ms2.validate([], [], [path], seeds=(43,))


def test_blank_line_in_a_score_file_is_not_malformed(tmp_path):
    path = score_file(tmp_path)
    with path.open("a") as stream:
        stream.write("\n")
    ms2.validate([path], [], [], seeds=(43,))


def test_needle_panel_complete_only_with_both_methods_and_unique_keys(tmp_path):
    rows = needle_rows()
    path = write_csv(tmp_path / "needle.csv", rows, ms2.NEEDLE_COLUMNS)
    result = ms2.validate(
        [], [], [path], seeds=(43,), mode="final", experiment="needle"
    )
    assert result.manifest["required_coverage_complete"]
    assert result.manifest["needle"]["matched_seeds"] == [43]

    write_csv(path, rows[: len(ms2.SIZES)], ms2.NEEDLE_COLUMNS)
    result = ms2.validate([], [], [path], seeds=(43,), experiment="needle")
    assert not result.manifest["required_coverage_complete"]
    assert result.manifest["needle"]["matched_seeds"] == []
    write_csv(path, [*rows, rows[-1]], ms2.NEEDLE_COLUMNS)
    with pytest.raises(ms2.InvalidInput, match="duplicate or conflicting needle key"):
        ms2.validate([], [], [path], seeds=(43,))


def test_training_provenance_records_hashes_and_identity(tmp_path):
    score = score_file(tmp_path / "scoring")
    training = tmp_path / "runs"
    run = training / "full" / "seed_43"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"seed": 43, "commit": "a02c7f6"}))
    weights = run / "step_1000.pt"
    torch.save({"seed": 43, "step": 1000, "model": {}}, weights)
    result = ms2.validate([score], [], [], training=training)
    evidence = result.manifest["training"][0]
    assert ".hydra/config.yaml" in evidence["missing_evidence"]
    assert evidence["run"]["metadata"]["commit"] == "a02c7f6"
    assert evidence["checkpoints"][1000]["stored_seed"] == 43
    assert (
        evidence["checkpoints"][1000]["sha256"]
        == hashlib.sha256(weights.read_bytes()).hexdigest()
    )
    torch.save({"seed": 44, "step": 1000, "model": {}}, weights)
    with pytest.raises(ms2.InvalidInput, match="checkpoint seed disagrees"):
        ms2.validate([score], [], [], training=training)
    (run / "run.json").write_text(json.dumps({"seed": 43, "step": 500}))
    with pytest.raises(ms2.InvalidInput, match="training progress contradicts"):
        ms2.validate([score], [], [], training=training)


def test_final_benchmark_accepts_a_complete_explicit_cohort(tmp_path):
    baseline_files(tmp_path)
    for method, step in product(ms2.METHODS, ms2.STEPS):
        score_file(tmp_path, method, 43, step)
    result = ms2.validate(
        [tmp_path], [tmp_path], [], seeds=(43,), experiment="benchmark"
    )
    assert result.manifest["required_coverage_complete"]
    assert result.manifest["needle"]["status"] == "absent"


def test_exploratory_and_final_cli_diagnostics(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    score = score_file(raw)
    original = score.read_bytes()

    def invoke(mode, out):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "ms2_analysis.py",
                "--mode",
                mode,
                "--scoring",
                str(raw),
                "--out",
                str(out),
            ],
        )
        return ms2.main()

    exploratory = tmp_path / "exploratory"
    assert invoke("exploratory", exploratory) == 0
    assert "EXPLORATORY" in (exploratory / "coverage.txt").read_text()
    final = tmp_path / "final"
    assert invoke("final", final) == 1
    assert not json.loads((final / "provenance.json").read_text())[
        "required_coverage_complete"
    ]
    assert invoke("exploratory", exploratory) == 2
    assert invoke("exploratory", raw / "report") == 2
    assert not (raw / "report").exists()
    assert score.read_bytes() == original
