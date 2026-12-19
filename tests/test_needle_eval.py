import sys

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from tabicl_reproduction import needle_eval
from tabicl_reproduction.model.classifier import NanoTabICLv2Classifier
from tabicl_reproduction.needle_eval import COLUMNS, evaluate, method_and_seed

SIZES = (8, 64)


def test_evaluate_rows(model):
    rows = evaluate(model, SIZES, dataset_seed=0)
    assert [r["n_negative"] for r in rows] == [8, 64]
    assert [r["n_train"] for r in rows] == [9, 65]  # the anchor is one more row
    for r in rows:
        assert r["dataset_seed"] == 0
        assert r["accuracy"] * 20 == round(r["accuracy"] * 20)  # 20 test rows
        assert 0 <= r["accuracy"] <= 1 and 0 < r["attention_entropy"] <= 1


@pytest.mark.parametrize("predicted, accuracy", [(0, 1.0), (1, 0.0), (None, 0.25)])
def test_accuracy_counts_the_anchor_class(model, monkeypatch, predicted, accuracy):
    # All test rows have the anchor's label 0.
    def predict(self, X):
        if predicted is None:  # the first 5 of 20 right
            return np.array([0] * 5 + [1] * 15)
        return np.full(len(X), predicted)

    monkeypatch.setattr(NanoTabICLv2Classifier, "predict", predict)
    assert [r["accuracy"] for r in evaluate(model, SIZES)] == [accuracy] * 2


def run_main(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["needle_eval", *map(str, args)])
    needle_eval.main()


def test_cli_appends_one_row_per_size(tmp_path, monkeypatch, make_run):
    out = tmp_path / "needle.csv"
    make_run(tmp_path / "full", seed=3, weights={"model": 7})
    make_run(tmp_path / "plain", seed=3, weights={"model": 7}, use_qassmax=False)
    for run in ("full", "plain"):
        run_main(monkeypatch, tmp_path / run, "--sizes", *SIZES, "--out", out)

    df = pd.read_csv(out)
    assert list(df.columns) == COLUMNS
    assert list(df["method"]) == ["full", "full", "no_qassmax", "no_qassmax"]
    assert set(df["seed"]) == {3} and set(df["step"]) == {7}
    assert list(df["n_negative"]) == [8, 64, 8, 64]


def test_cli_refuses_rows_it_already_has(tmp_path, monkeypatch, make_run):
    out = tmp_path / "needle.csv"
    make_run(tmp_path / "run", seed=3, weights={"model": 7})
    run_main(monkeypatch, tmp_path / "run", "--sizes", 8, "--out", out)
    with pytest.raises(SystemExit, match="already has"):
        run_main(monkeypatch, tmp_path / "run", "--sizes", 8, "--out", out)
    assert len(pd.read_csv(out)) == 1
    # Another needle dataset is new data, not a duplicate.
    run_main(
        monkeypatch, tmp_path / "run", "--sizes", 8, "--out", out, "--dataset-seed", 1
    )
    assert len(pd.read_csv(out)) == 2
    # So are the weights of another step.
    state = torch.load(tmp_path / "run" / "checkpoints" / "last.ckpt")
    state |= {"global_step": 8}
    torch.save(state, tmp_path / "run" / "checkpoints" / "step_8.ckpt")
    run_main(
        monkeypatch, tmp_path / "run", "--weights", "step_8", "--sizes", 8, "--out", out
    )
    assert list(pd.read_csv(out)["step"]) == [7, 7, 8]


def test_cli_reads_runs_from_before_the_lightning_refactor(
    tmp_path, monkeypatch, make_run
):
    out = tmp_path / "needle.csv"
    make_run(tmp_path / "run", seed=5, weights={"model": 9}, layout="old")
    run_main(monkeypatch, tmp_path / "run", "--sizes", 8, "--out", out)
    df = pd.read_csv(out)
    assert df["method"].tolist() == ["full"]
    assert (df["seed"].tolist(), df["step"].tolist()) == ([5], [9])


def test_method_and_seed():
    # Runs from before the switch have no use_qassmax key and used QASSMax.
    assert method_and_seed(OmegaConf.create({"model": {"embed_dim": 16}}), 1) == (
        "full",
        1,
    )
    plain = OmegaConf.create({"model": {"use_qassmax": False}})
    assert method_and_seed(plain, 2) == ("no_qassmax", 2)
    with pytest.raises(ValueError, match="no seed"):
        method_and_seed(OmegaConf.create({"model": {}}), None)
    # A no_target_embedding run must not be labelled full.
    no_target = OmegaConf.create({"model": {"use_target_aware_embedding": False}})
    with pytest.raises(ValueError, match="no target-aware embedding"):
        method_and_seed(no_target, 3)
