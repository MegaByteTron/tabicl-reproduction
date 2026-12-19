import sys

import numpy as np
import pandas as pd
import pytest
import torch
from hydra_zen import instantiate, make_config, to_yaml
from omegaconf import OmegaConf

from tabicl_reproduction import needle_eval
from tabicl_reproduction.model.classifier import NanoTabICLv2Classifier
from tabicl_reproduction.needle_eval import COLUMNS, evaluate, run_info
from tabicl_reproduction.training.configs import TinyModel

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


def make_run(path, use_qassmax, seed=3, step=7):
    """A run folder like training writes: the config and model.pt."""
    model_config = TinyModel(use_qassmax=use_qassmax)
    config = make_config(model=model_config, cfg={"seed": seed})
    (path / ".hydra").mkdir(parents=True)
    (path / ".hydra" / "config.yaml").write_text(to_yaml(config))
    model = instantiate(model_config)
    torch.save({"model": model.state_dict(), "step": step}, path / "model.pt")


def run_main(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["needle_eval", *map(str, args)])
    needle_eval.main()


def test_cli_appends_one_row_per_size(tmp_path, monkeypatch):
    out = tmp_path / "needle.csv"
    make_run(tmp_path / "full", use_qassmax=True)
    make_run(tmp_path / "plain", use_qassmax=False)
    for run in ("full", "plain"):
        run_main(monkeypatch, tmp_path / run, "--sizes", *SIZES, "--out", out)

    df = pd.read_csv(out)
    assert list(df.columns) == COLUMNS
    assert list(df["method"]) == ["full", "full", "no_qassmax", "no_qassmax"]
    assert set(df["seed"]) == {3} and set(df["step"]) == {7}
    assert list(df["n_negative"]) == [8, 64, 8, 64]


def test_cli_refuses_rows_it_already_has(tmp_path, monkeypatch):
    out = tmp_path / "needle.csv"
    make_run(tmp_path / "run", use_qassmax=True)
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
    state = torch.load(tmp_path / "run" / "model.pt")
    torch.save(state | {"step": 8}, tmp_path / "run" / "step_8.pt")
    run_main(
        monkeypatch, tmp_path / "run", "--weights", "step_8", "--sizes", 8, "--out", out
    )
    assert list(pd.read_csv(out)["step"]) == [7, 7, 8]


def test_run_info():
    # Runs from before the switch have no use_qassmax key and used QASSMax.
    old = OmegaConf.create({"model": {"embed_dim": 16}, "cfg": {"seed": 1}})
    assert run_info(old) == ("full", 1)
    plain = OmegaConf.create({"model": {"use_qassmax": False}, "cfg": {"seed": 2}})
    assert run_info(plain) == ("no_qassmax", 2)
    with pytest.raises(ValueError, match="no seed"):
        run_info(OmegaConf.create({"model": {}, "cfg": {"seed": None}}))
    # A no_target_embedding run must not be labelled full.
    no_target = {"model": {"use_target_aware_embedding": False}, "cfg": {"seed": 3}}
    with pytest.raises(ValueError, match="no target-aware embedding"):
        run_info(OmegaConf.create(no_target))
