import inspect
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize
from hydra_zen import load_from_yaml, save_as_yaml, store, zen
from omegaconf import DictConfig

from tabicl_reproduction import train_apply as workflow
from tabicl_reproduction.data import TableSample
from tabicl_reproduction.model import NanoTabICLv2
from tabicl_reproduction.results import compute_metrics
from tabicl_reproduction.training import stores  # noqa: F401
from tabicl_reproduction.training.checkpoint import (
    CHECKPOINT_CONFIG,
    Checkpointer,
    CheckpointPlan,
    load_model,
)
from tabicl_reproduction.training.train import main as train_main
from tabicl_reproduction.training.train import set_seed
from tabicl_reproduction.training.trainer import Trainer


@pytest.fixture
def config():
    store.add_to_hydra_store(overwrite_ok=True)
    with initialize(version_base=None):
        return compose(
            config_name="root",
            overrides=[
                "model=tiny",
                "model.n_cls_rows=8",
                "device=cpu",
                "precision=fp32",
                "accum_steps=1",
                "epochs=1",
                "steps_per_epoch=2",
                "data.n_samples=24",
                "data.max_samples=null",
                "data.max_features=3",
                "data.num_workers=0",
            ],
        )


@pytest.fixture
def tabpfn(monkeypatch, tmp_path):
    if not hasattr(TableSample, "categorical_features"):
        monkeypatch.setattr(TableSample, "categorical_features", (), raising=False)
    monkeypatch.setitem(
        workflow.BENCHMARKS, "tabpfn_val", {"valid": 42, "bad": 4, "skip": 8}
    )
    monkeypatch.setattr(workflow, "default_data_dir", lambda: tmp_path)
    sample = TableSample(
        torch.tensor(
            [
                [0.0, 1.0, 0.0],
                [1.0, 3.0, 1.0],
                [2.0, 2.0, 5.0],
                [3.0, 0.0, 2.0],
                [4.0, 5.0, 1.0],
                [5.0, 4.0, 0.0],
            ]
        ),
        torch.tensor([2, 1, 0, 0, 1, 2]),
        torch.tensor([[5.0, 6.0, 0.0], [1.0, 2.0, 3.0], [3.0, 4.0, 2.0]]),
        torch.tensor([2, -1, 0]),
        dataset_id=42,
    )
    instances = []

    class FakeOpenML:
        def __init__(self, datasets, data_dir, *, max_train, split_seed):
            instances.append((max_train, split_seed))

        def load(self, name):
            if name == "bad":
                raise OSError("fixture loading failure")
            if name == "skip":
                return TableSample(
                    sample.X_train,
                    torch.zeros_like(sample.y_train),
                    sample.X_test,
                    sample.y_test,
                    dataset_id=8,
                )
            return sample

    monkeypatch.setattr(workflow, "OpenMLDataset", FakeOpenML)
    return sample, instances


def test_train_restore_and_score(config, tabpfn, tmp_path):
    sample, instances = tabpfn
    config.evaluator = "unused benchmark evaluator"
    config.checkpoint_steps = [1]
    result = workflow.train_apply(config=config, out_dir=tmp_path, seed=19, n_orders=6)
    torch.manual_seed(928)
    restored = workflow.train_apply(checkpoint=tmp_path, device="cpu", n_orders=6)
    assert instances == [(2048, 0), (2048, 1)] * 2
    assert (result.method, result.dataset, result.training_step) == (
        "full",
        "tabpfn_val",
        2,
    )
    assert [(r.table_id, r.split_seed, r.status) for r in result.tables] == [
        (table_id, seed, status)
        for seed in (0, 1)
        for table_id, status in (("42", "ok"), ("4", "error"), ("8", "skipped"))
    ]
    assert "fixture loading failure" in (result.tables[1].error or "")
    assert not (tmp_path / "best.pt").exists()
    assert (tmp_path / "step_1.pt").exists()
    assert result.seed == restored.seed == 19
    assert config.evaluator == "unused benchmark evaluator"
    for fresh, loaded in zip(result.tables, restored.tables, strict=True):
        if fresh.status == "ok":
            p = fresh.probabilities
            assert p is not None and loaded.probabilities is not None
            assert fresh.predictions is not None and fresh.class_ids is not None
            assert fresh.y_true is not None
            assert torch.equal(p, loaded.probabilities)
            assert torch.equal(fresh.y_true, sample.y_test)
            assert torch.equal(fresh.class_ids, torch.arange(3))
            assert torch.equal(fresh.predictions, p.argmax(dim=1))
            torch.testing.assert_close(p.sum(1), torch.ones(3))
            assert "log_loss" in compute_metrics(fresh.y_true, p)

    single_order = workflow.train_apply(checkpoint=tmp_path, device="cpu", n_orders=1)
    averaged = result.tables[0].probabilities
    unaveraged = single_order.tables[0].probabilities
    assert averaged is not None and unaveraged is not None
    assert not torch.equal(averaged, unaveraged)
    with pytest.raises(ValueError, match="not predetermined"):
        workflow.train_apply(checkpoint=tmp_path, training_step=3)
    with pytest.raises(ValueError, match="recorded seed"):
        workflow.train_apply(checkpoint=tmp_path, seed=20)
    bad_config = load_from_yaml(tmp_path / CHECKPOINT_CONFIG)
    assert isinstance(bad_config, DictConfig)
    bad_config.model.row_nhead = 4
    with pytest.raises(ValueError, match="Requested model configuration"):
        workflow.train_apply(checkpoint=tmp_path, config=bad_config)
    save_as_yaml(bad_config, tmp_path / CHECKPOINT_CONFIG)
    with pytest.raises(ValueError, match="training provenance"):
        workflow.train_apply(checkpoint=tmp_path)


def test_refuses_metric_selected_or_unverified_checkpoints(config, tabpfn, tmp_path):
    workflow.train_apply(config=config, out_dir=tmp_path, n_orders=1)
    state = torch.load(tmp_path / "model.pt", weights_only=True)
    path = tmp_path / "renamed.pt"
    torch.save(state | {"selection": "metric"}, path)
    with pytest.raises(ValueError, match="final or scheduled weights"):
        workflow.train_apply(checkpoint=path)
    torch.save(state | {"selection": "final", "optimizer_updates": 1}, path)
    with pytest.raises(ValueError, match="1 optimizer updates"):
        workflow.train_apply(checkpoint=path)
    with pytest.raises(ValueError, match="model.pt"):
        workflow.train_apply(checkpoint=tmp_path / "best.pt")

    torch.save(state | {"provenance": None}, path)
    with pytest.raises(ValueError, match="missing or incompatible training provenance"):
        workflow.train_apply(checkpoint=path)
    torch.save(state | {"provenance": state["provenance"] | {"seed": 12}}, path)
    with pytest.raises(ValueError, match="incompatible training provenance"):
        workflow.train_apply(checkpoint=path)

    torch.save(state, path)
    assert (
        workflow.train_apply(checkpoint=path, device="cpu", n_orders=1).training_step
        == 2
    )


def test_skipped_updates_prevent_evaluation(config, tabpfn, monkeypatch, tmp_path):
    def train_epoch(self, tables, n_steps, *, checkpointer):
        self.step = n_steps
        self.skipped_steps = 1

    monkeypatch.setattr(Trainer, "train_epoch", train_epoch)
    with pytest.raises(RuntimeError, match="completed 1 optimizer updates, expected 2"):
        workflow.train_apply(config=config, out_dir=tmp_path)
    assert not tabpfn[1]
    assert not (tmp_path / "model.pt").exists()


def test_standard_run_exports_learning_curve_without_changing_training(
    config, tabpfn, tmp_path
):
    run = zen(train_main, pre_call=lambda cfg: set_seed(cfg.cfg.seed))
    config.cfg.seed = 33
    config.out_dir = str(tmp_path / "scheduled")
    config.checkpoint_steps = [1, 2]
    config.monitor = "epoch/loss"  # Fixed-step mode cannot save a metric-selected file.
    run(config)

    root = tmp_path / "scheduled"
    assert not (root / "best.pt").exists()
    for step in (1, 2):
        checkpoint = root / f"step_{step}.pt"
        result = workflow.train_apply(
            checkpoint=checkpoint, training_step=step, device="cpu"
        )
        assert (result.training_step, result.seed, result.tables[0].status) == (
            step,
            33,
            "ok",
        )
    assert workflow.train_apply(checkpoint=root, device="cpu").seed == 33

    config.out_dir = str(tmp_path / "plain")
    config.checkpoint_steps = None
    run(config)
    scheduled = torch.load(root / "model.pt", weights_only=True)["model"]
    final_step = torch.load(root / "step_2.pt", weights_only=True)["model"]
    plain = torch.load(tmp_path / "plain" / "model.pt", weights_only=True)["model"]
    for key in plain:
        assert torch.equal(plain[key], scheduled[key]), key
        assert torch.equal(final_step[key], scheduled[key]), key

    config.resume = str(root)
    config.cfg.seed = 34
    config.checkpoint_steps = [1, 2]
    with pytest.raises(ValueError, match="original training plan and seed"):
        run(config)


def test_scheduled_resume_finishes_accumulated_update(config, monkeypatch, tmp_path):
    run = zen(train_main, pre_call=lambda cfg: set_seed(cfg.cfg.seed))
    config.accum_steps = 8
    config.checkpoint_steps = [1, 2]
    interrupted = tmp_path / "interrupted"
    config.out_dir = str(interrupted)
    original = Trainer.train_step

    def stop_during_first_update(self, table):
        loss = original(self, table)
        if self.tables_seen == 3:
            assert self.step == 0
            self.stop_requested = True
        return loss

    with monkeypatch.context() as patch:
        patch.setattr(Trainer, "train_step", stop_during_first_update)
        with pytest.raises(
            RuntimeError, match="stopped after 1 of 2 optimizer updates"
        ):
            run(config)
    assert json.loads((interrupted / "run.json").read_text())["status"] == "stopped"
    assert not (interrupted / "model.pt").exists()
    stopped = torch.load(interrupted / "last.pt", weights_only=True)["trainer"]
    assert (stopped["step"], stopped["tables_seen"], stopped["skipped_steps"]) == (
        1,
        8,
        0,
    )

    resumed = tmp_path / "resumed"
    config.out_dir = str(resumed)
    config.resume = str(interrupted)
    run(config)
    assert (resumed / "step_1.pt").read_bytes() == (
        interrupted / "step_1.pt"
    ).read_bytes()
    final = torch.load(resumed / "model.pt", weights_only=True)
    final_snapshot = torch.load(resumed / "step_2.pt", weights_only=True)
    assert final["step"] == final["optimizer_updates"] == 2
    for key in final["model"]:
        assert torch.equal(final["model"][key], final_snapshot["model"][key]), key

    uninterrupted = tmp_path / "uninterrupted"
    config.out_dir = str(uninterrupted)
    config.resume = None
    run(config)

    resumed_state = torch.load(resumed / "last.pt", weights_only=True)["trainer"]
    reference = torch.load(uninterrupted / "last.pt", weights_only=True)["trainer"]
    assert resumed_state["tables_seen"] == 16
    for key in (
        "model",
        "optimizer",
        "scheduler",
        "step",
        "epoch",
        "tables_seen",
        "skipped_steps",
    ):
        torch.testing.assert_close(
            resumed_state[key], reference[key], rtol=0, atol=0, msg=key
        )
    rng, reference_rng = resumed_state["rng"], reference["rng"]
    assert rng["python"] == reference_rng["python"]
    torch.testing.assert_close(rng["torch"], reference_rng["torch"], rtol=0, atol=0)
    name, keys, *position = rng["numpy"]
    expected_name, expected_keys, *expected_position = reference_rng["numpy"]
    assert (name, position) == (expected_name, expected_position)
    torch.testing.assert_close(keys, expected_keys, rtol=0, atol=0)


@pytest.mark.parametrize("failure", ["skip", "missing"])
def test_incomplete_standard_run_fails(config, monkeypatch, tmp_path, failure):
    run = zen(train_main, pre_call=lambda cfg: set_seed(cfg.cfg.seed))
    config.out_dir = str(tmp_path)
    config.checkpoint_steps = [1, 2]
    if failure == "skip":

        def skipped_update(self):
            self.step += 1
            self.skipped_steps += 1
            self._pending = 0

        monkeypatch.setattr(Trainer, "_update", skipped_update)
        message = "skipped optimizer update 1"
    else:
        monkeypatch.setattr(Checkpointer, "maybe_save", lambda self, trainer: False)
        message = "Missing scheduled checkpoint"
    with pytest.raises(RuntimeError, match=message):
        run(config)
    assert json.loads((tmp_path / "run.json").read_text())["status"] == "failed"
    assert not (tmp_path / "model.pt").exists()


def test_provisional_ms2_training_plan(config):
    config.epochs = 10
    config.steps_per_epoch = 1000
    config.accum_steps = 8
    steps = list(range(1000, 10001, 1000))
    config.checkpoint_steps = steps
    plan = CheckpointPlan.from_config(config)
    assert plan.total_steps == 10000
    assert plan.checkpoint_steps == tuple(steps)
    assert config.accum_steps * plan.total_steps == 80000

    config.evaluator = "benchmark evaluator"
    with pytest.raises(ValueError, match="requires evaluator=null"):
        CheckpointPlan.from_config(config)


@pytest.mark.parametrize(
    ("method", "missing_key"),
    [
        ("full", None),
        ("no target embedding", "y_embed_in"),
        ("no qassmax", "ssmax_layer"),
    ],
)
def test_variant_trains_and_restores_with_structural_weights(
    config, tabpfn, tmp_path, method, missing_key
):
    canonical = method.replace(" ", "_")
    if (
        canonical == "no_qassmax"
        and "use_qassmax" not in inspect.signature(NanoTabICLv2).parameters
    ):
        pytest.skip("QASSMax switch branch has not landed")
    config.checkpoint_steps = [1, 2]
    fresh = workflow.train_apply(method, config=config, out_dir=tmp_path)
    restored = workflow.train_apply(method, checkpoint=tmp_path, device="cpu")
    assert fresh.method == restored.method == canonical
    p, q = fresh.tables[0].probabilities, restored.tables[0].probabilities
    assert p is not None and q is not None and torch.equal(p, q)
    saved = load_from_yaml(tmp_path / CHECKPOINT_CONFIG)
    assert isinstance(saved, DictConfig)
    assert saved.model.use_target_aware_embedding is (
        canonical != "no_target_embedding"
    )
    assert saved.model.get("use_qassmax", True) is (canonical != "no_qassmax")
    if missing_key is not None:
        with pytest.raises(ValueError, match="conflicts with the requested method"):
            workflow.train_apply("full", checkpoint=tmp_path)
        with pytest.raises(RuntimeError, match=missing_key):
            load_model(
                workflow.instantiate(config.model),
                tmp_path / "step_1.pt",
                fixed_step=1,
                plan=CheckpointPlan.from_config(saved),
            )


@pytest.mark.parametrize("steps", [[0], [1, 1], [3]])
def test_rejects_invalid_checkpoint_schedule(config, tabpfn, steps, tmp_path):
    config.checkpoint_steps = steps
    with pytest.raises(ValueError, match="checkpoint_steps"):
        workflow.train_apply(config=config, out_dir=tmp_path)


@pytest.mark.parametrize(
    ("method", "flag"),
    [
        ("no_qassmax", "use_qassmax"),
        ("no qassmax", "use_qassmax"),
    ],
)
def test_method_requires_its_switch(method, flag):
    if flag in inspect.signature(NanoTabICLv2).parameters:
        pytest.skip("switch is available")
    with pytest.raises(RuntimeError, match=flag):
        workflow.train_apply(method)


def test_needle_uses_owner_defaults_with_seed_zero(config, monkeypatch):
    sizes = [4, 8]
    calls = []

    def fixture_needle(*, seed):
        calls.append(seed)
        for size in sizes:
            yield TableSample(
                torch.randn(5, 2),
                torch.arange(5),
                torch.ones(2, 2),
                torch.zeros(2, dtype=torch.long),
                dataset_id=size,
            )

    monkeypatch.setattr(
        workflow,
        "import_module",
        lambda name: SimpleNamespace(NeedleDataset=fixture_needle),
    )
    for seed in (7, 42):
        result = workflow.train_apply(
            dataset="needle", config=config, seed=seed, training_step=1, n_orders=1
        )
        assert [row.table_id for row in result.tables] == ["4", "8"]
        assert [row.split_seed for row in result.tables] == [0, 0]
        assert [row.status for row in result.tables] == ["ok", "ok"]
        assert result.seed == seed
    assert calls == [0, 0]


def test_rejects_bad_inputs():
    with pytest.raises(ValueError, match="Unknown method"):
        workflow.train_apply("other")
    with pytest.raises(ValueError, match="Unknown dataset"):
        workflow.train_apply(dataset="prior")
    with pytest.raises(ValueError, match="positive integer"):
        workflow.train_apply(training_step=0)


def test_missing_benchmark_dependencies_are_reported(monkeypatch):
    if not hasattr(TableSample, "categorical_features"):
        with pytest.raises(RuntimeError, match="corrected OpenML preprocessing"):
            workflow.train_apply()

    def missing_needle(name):
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(workflow, "import_module", missing_needle)
    with pytest.raises(RuntimeError, match="feat/needle-data"):
        workflow.train_apply(dataset="needle")


def test_cli(config, tabpfn, monkeypatch, tmp_path):
    config_path = tmp_path / "settings.yaml"
    save_as_yaml(config, config_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts/train_apply.py",
            f"config={config_path}",
            f"hydra.run.dir={tmp_path}",
            "training_step=1",
            "seed=29",
            "device=cpu",
            "n_orders=1",
        ],
    )
    with pytest.raises(SystemExit) as exit_info:
        workflow.cli()
    assert exit_info.value.code == 1  # per-table error reported after saving
    artifact = torch.load(tmp_path / "predictions.pt", weights_only=True)
    assert artifact["training_step"] == 1
    assert artifact["seed"] == 29
    assert len(artifact["tables"]) == 6
    assert (tmp_path / "training" / "model.pt").is_file()
