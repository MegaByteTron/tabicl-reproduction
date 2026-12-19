import sys

import pandas as pd
import pytest
import torch
from hydra_zen import save_as_yaml
from omegaconf import OmegaConf

from tabicl_reproduction import score
from tabicl_reproduction.data import PriorDataset, TableSample
from tabicl_reproduction.model.model import NanoTabICLv2
from tabicl_reproduction.score import predict_proba


def small_table():
    return PriorDataset(n_samples=60, max_features=6, max_classes=4).sample()


def test_one_order_is_a_plain_forward_pass(model):
    table = small_table()
    n_classes = int(table.y_train.max()) + 1
    x = torch.cat([table.X_train, table.X_test]).unsqueeze(0)
    with torch.no_grad():
        logits = model(x, table.y_train.unsqueeze(0))[0, :, :n_classes]
    expected = torch.softmax(logits, dim=-1)
    assert torch.allclose(predict_proba(model, table, n_orders=1), expected)


def test_orders_are_averaged(model):
    table = small_table()
    n_classes = int(table.y_train.max()) + 1
    proba = predict_proba(model, table)
    assert proba.shape == (len(table.X_test), n_classes)
    assert torch.allclose(proba.sum(dim=1), torch.ones(len(table.X_test)))
    assert torch.equal(proba, predict_proba(model, table))  # reproducible
    assert not torch.allclose(proba, predict_proba(model, table, n_orders=1))


SIZES = {"embed_dim": 16, "col_num_blocks": 1, "row_num_blocks": 1}


def fake_run(run_dir, weights=None, seed=42, saved_seed=None, **switches):
    """A training run folder: the resolved config and weights, as training writes them."""
    (run_dir / ".hydra").mkdir(parents=True)
    model = NanoTabICLv2(
        max_classes=10,
        out_dim=10,
        icl_num_blocks=1,
        embed_dim=SIZES["embed_dim"],
        col_num_blocks=SIZES["col_num_blocks"],
        row_num_blocks=SIZES["row_num_blocks"],
        **switches,
    )
    # weights file name -> the step it was saved at
    for name, step in (weights or {"model": 1000}).items():
        state = {"model": model.state_dict(), "step": step}
        if saved_seed is not None:  # weights that record their seed
            state["provenance"] = {"seed": saved_seed}
        torch.save(state, run_dir / f"{name}.pt")
    config = {
        "_target_": "tabicl_reproduction.model.model.NanoTabICLv2",
        "max_classes": 10,
        "out_dim": "${.max_classes}",  # as in a real run's config
        "icl_num_blocks": 1,
        **SIZES,
        **switches,
    }
    save_as_yaml(
        {"cfg": {"seed": seed}, "model": config}, run_dir / ".hydra" / "config.yaml"
    )


def run_score(monkeypatch, *args):
    sources = []

    def fake_result_tables(limit, source):
        sources.append(source)
        info = {"source": "tabpfn_val", "split_seed": 0, "data_version": None}
        tables = [TableSample(*small_table(), dataset_id=i) for i in range(2)]
        X_train, y_train, X_test, y_test = small_table()
        one_class = TableSample(X_train, 0 * y_train, X_test, 0 * y_test, 2)
        yield info, [*tables, one_class]

    monkeypatch.setattr(score, "result_tables", fake_result_tables)
    monkeypatch.setattr(sys, "argv", ["score", *map(str, args)])
    score.main()
    return sources


def test_score_command(tmp_path, monkeypatch):
    fake_run(tmp_path / "run")
    out = tmp_path / "results"
    sources = run_score(monkeypatch, tmp_path / "run", "--out", out)

    assert sources == ["tabpfn_val"]  # the saved prior tables only with --source all
    rows = pd.read_csv(out / "full_seed42_step1000.csv")  # model.pt by default
    assert rows["table_id"].tolist() == [0, 1, 2]
    assert rows["status"].tolist() == ["ok", "ok", "skipped"]  # one class
    assert (rows["model"] == "full").all()
    assert (rows["seed"] == 42).all()
    assert (rows["checkpoint_step"] == 1000).all()
    assert (out / "summary.txt").exists()


def test_one_file_per_step(tmp_path, monkeypatch):
    fake_run(tmp_path / "run", weights={"step_1000": 1000, "model": 2000}, seed=43)
    out = tmp_path / "results"
    args = ["--weights", "step_1000", "model", "--source", "all", "--out", out]
    sources = run_score(monkeypatch, tmp_path / "run", *args)

    assert sources == ["all", "all"]
    for step in (1000, 2000):
        rows = pd.read_csv(out / f"full_seed43_step{step}.csv")
        assert (rows["checkpoint_step"] == step).all()
        assert (rows["seed"] == 43).all()


@pytest.mark.parametrize(
    ("switches", "method"),
    [
        ({}, "full"),
        ({"use_target_aware_embedding": True}, "full"),
        ({"use_target_aware_embedding": False}, "no_target_embedding"),
        ({"use_qassmax": False}, "no_qassmax"),
        (
            {"use_target_aware_embedding": False, "use_qassmax": False},
            "no_target_embedding+no_qassmax",
        ),
    ],
)
def test_method_name(switches, method):
    assert score.method_name(OmegaConf.create(switches)) == method


def test_method_comes_from_the_run_config(tmp_path, monkeypatch):
    fake_run(tmp_path / "run", use_target_aware_embedding=False)
    run_score(monkeypatch, tmp_path / "run", "--out", tmp_path / "results")
    out_csv = tmp_path / "results" / "no_target_embedding_seed42_step1000.csv"
    rows = pd.read_csv(out_csv)
    assert (rows["model"] == "no_target_embedding").all()


def test_missing_weights_stop_before_any_scoring(tmp_path, monkeypatch):
    fake_run(tmp_path / "run")
    out = tmp_path / "results"
    with pytest.raises(SystemExit, match="step_1000.pt does not exist"):
        run_score(
            monkeypatch,
            tmp_path / "run",
            "--weights",
            "model",
            "step_1000",
            "--out",
            out,
        )
    assert not out.exists()


def test_existing_output_stops_before_any_scoring(tmp_path, monkeypatch):
    fake_run(tmp_path / "run", weights={"step_1000": 1000, "model": 2000})
    out = tmp_path / "results"
    out.mkdir()
    (out / "full_seed42_step2000.csv").write_text("")  # step 2000 already scored
    args = ["--weights", "step_1000", "model", "--out", out]
    with pytest.raises(SystemExit, match="already exists"):
        run_score(monkeypatch, tmp_path / "run", *args)
    assert not (out / "full_seed42_step1000.csv").exists()


@pytest.mark.parametrize("weights", [["step_2000", "model"], ["model", "model"]])
def test_same_step_twice_is_refused(tmp_path, monkeypatch, weights):
    # model.pt holds the same weights as the last step checkpoint.
    fake_run(tmp_path / "run", weights={"step_2000": 2000, "model": 2000})
    out = tmp_path / "results"
    with pytest.raises(SystemExit, match="same step"):
        run_score(monkeypatch, tmp_path / "run", "--weights", *weights, "--out", out)
    assert not out.exists()


def test_run_without_seed_is_refused(tmp_path, monkeypatch):
    fake_run(tmp_path / "run", seed=None)
    with pytest.raises(SystemExit, match="no cfg.seed"):
        run_score(monkeypatch, tmp_path / "run", "--out", tmp_path / "results")


def test_weights_from_another_seed_are_refused(tmp_path, monkeypatch):
    fake_run(tmp_path / "run", seed=42, saved_seed=43)
    out = tmp_path / "results"
    with pytest.raises(SystemExit, match="trained with seed 43, not 42"):
        run_score(monkeypatch, tmp_path / "run", "--out", out)
    assert not out.exists()


def test_matching_saved_seed_is_scored(tmp_path, monkeypatch):
    fake_run(tmp_path / "run", seed=42, saved_seed=42)
    run_score(monkeypatch, tmp_path / "run", "--out", tmp_path / "results")
    assert (tmp_path / "results" / "full_seed42_step1000.csv").exists()


def test_interrupted_scoring_leaves_no_finished_file(tmp_path, monkeypatch):
    fake_run(tmp_path / "run")
    out = tmp_path / "results"

    def interrupted(limit, source):
        yield (
            {"source": "tabpfn_val", "split_seed": 0, "data_version": None},
            [TableSample(*small_table(), dataset_id=0)],
        )
        raise KeyboardInterrupt  # e.g. the job was stopped

    monkeypatch.setattr(score, "result_tables", interrupted)
    monkeypatch.setattr(
        sys, "argv", ["score", str(tmp_path / "run"), "--out", str(out)]
    )
    with pytest.raises(KeyboardInterrupt):
        score.main()
    assert not (out / "full_seed42_step1000.csv").exists()
    assert (out / "full_seed42_step1000.csv.partial").exists()

    # Scoring again starts the file from scratch.
    run_score(monkeypatch, tmp_path / "run", "--out", out)
    rows = pd.read_csv(out / "full_seed42_step1000.csv")
    assert rows["table_id"].tolist() == [0, 1, 2]  # no rows left from the first try
    assert not (out / "full_seed42_step1000.csv.partial").exists()
