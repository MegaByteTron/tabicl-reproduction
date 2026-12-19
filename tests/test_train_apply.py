import shutil
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize
from hydra_zen import launch, load_from_yaml, save_as_yaml, store, zen

from tabicl_reproduction import train_apply as workflow
from tabicl_reproduction.data import TableSample, load_data
from tabicl_reproduction.data.needle import needle_table
from tabicl_reproduction.results import compute_metrics
from tabicl_reproduction.score import predict_proba
from tabicl_reproduction.train_apply import train_apply

# A 4-step run (weights at steps 2 and 4) that takes seconds on a CPU.
TINY = (
    "model=tiny",
    "experiment.max_steps=4",
    "experiment.save_every=2",
    "experiment.eval_every_n_steps=2",
    "experiment.checkpoint_every_n_steps=2",
    "experiment.accum_steps=1",
    "data.n_samples=24",
    "data.max_samples=null",
    "data.max_features=3",
    "data.num_workers=0",
    "trainer.accelerator=cpu",
    "trainer.precision=fp32",
    "logger=none",
)


def table(n_classes: int, dataset_id: int) -> TableSample:
    g = torch.Generator().manual_seed(dataset_id)
    return TableSample(
        torch.randn(12, 3, generator=g),
        torch.arange(12) % n_classes,
        torch.randn(5, 3, generator=g),
        torch.arange(5) % n_classes,
        dataset_id=dataset_id,
    )


@pytest.fixture(autouse=True)
def fake_tabpfn(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # new runs go to runs/ in here

    def result_tables(source):
        assert source == "tabpfn_val"
        for split_seed in (0, 1):
            # The one-class table can't be predicted and is skipped.
            yield {"split_seed": split_seed}, [table(3, 31), table(1, 37)]

    monkeypatch.setattr(workflow, "result_tables", result_tables)


@pytest.fixture
def run(fake_tabpfn) -> Path:
    run_dir = Path("runs/full/seed_3")
    workflow.train("full", 3, run_dir, TINY)
    return run_dir


def test_protocol_is_the_ms2_run(tmp_path):
    config = workflow_config(tmp_path)
    assert (config.experiment.max_steps, config.experiment.save_every) == (10_000, 1000)
    assert config.experiment.eval_every_n_steps == 1000
    # The rest comes from the root defaults: small model, no evaluator.
    assert (config.model.embed_dim, config.model.icl_num_blocks) == (96, 4)
    assert config.evaluator._target_.endswith("nothing")


def workflow_config(run_dir):
    """The config train() composes for a full run, without running it."""
    import configs.store  # noqa: F401

    store.add_to_hydra_store(overwrite_ok=True)
    with initialize(version_base=None):
        return compose(
            "train",
            overrides=["experiment=ms2", f"experiment.run_dir={run_dir}"],
        )


def test_trains_then_restores_the_same_predictions():
    fresh = train_apply("no qassmax", seed=3, overrides=TINY)
    run_dir = Path("runs/no_qassmax/seed_3")
    ckpts = sorted(p.name for p in (run_dir / "checkpoints").glob("step_*.ckpt"))
    assert ckpts == ["step_2.ckpt", "step_4.ckpt"]
    config = load_from_yaml(run_dir / ".hydra" / "config.yaml")
    assert (config.experiment.seed, config.model.use_qassmax) == (3, False)

    restored = train_apply("no_qassmax", seed=3, checkpoint=run_dir, device="cpu")
    assert [(p.table_id, p.split_seed) for p in fresh] == [("31", 0), ("31", 1)]
    for new, loaded in zip(fresh, restored, strict=True):
        torch.testing.assert_close(new.proba, loaded.proba)
        assert new.proba.shape == (5, 3)
        torch.testing.assert_close(new.proba.sum(1), torch.ones(5))
        assert torch.equal(new.y_test, table(3, 31).y_test)
        assert "log_loss" in compute_metrics(new.y_test, new.proba)

    # The 8 column orders of score.py.
    model, _ = workflow.restore("no_qassmax", 3, run_dir)
    expected = predict_proba(model.eval(), table(3, 31), n_orders=8)
    torch.testing.assert_close(fresh[0].proba, expected)

    with pytest.raises(FileExistsError, match="already has a run"):
        train_apply("no qassmax", seed=3, overrides=TINY)
    # The refused attempt left the run's config as it was.
    assert load_from_yaml(run_dir / ".hydra" / "config.yaml") == config


def test_restore_checks_method_seed_and_step(run):
    with pytest.raises(ValueError, match="not a no_target_embedding run"):
        workflow.restore("no_target_embedding", 3, run)
    with pytest.raises(ValueError, match="seed 3, not 4"):
        workflow.restore("full", 4, run)
    with pytest.raises(FileNotFoundError):
        workflow.restore("full", 3, run, step=5)

    first, _ = workflow.restore("full", 3, run, step=2)
    last, max_classes = workflow.restore("full", 3, run)
    assert max_classes == 10
    assert any(
        not torch.equal(a, b)
        for a, b in zip(first.parameters(), last.parameters(), strict=True)
    )

    # A run without save_every: the last weights are those of the last step ...
    (run / "checkpoints" / "step_4.ckpt").unlink()
    workflow.restore("full", 3, run)
    # ... unless it stopped early.
    shutil.copy(run / "checkpoints" / "step_2.ckpt", run / "checkpoints" / "last.ckpt")
    with pytest.raises(ValueError, match="from step 2, not 4"):
        workflow.restore("full", 3, run)


def test_restores_runs_from_before_the_lightning_refactor(tmp_path, make_run):
    # cfg.seed, epochs * steps_per_epoch, step_N.pt and model.pt
    run = make_run(tmp_path / "old", {"step_2": 2, "model": 4}, seed=3, layout="old")
    for step in (None, 2, 4):  # None = model.pt, the last step
        workflow.restore("full", 3, run, step=step)
    with pytest.raises(ValueError, match="not a no_qassmax run"):
        workflow.restore("no_qassmax", 3, run)
    with pytest.raises(ValueError, match="seed 3, not 4"):
        workflow.restore("full", 4, run)
    assert len(train_apply("full", seed=3, checkpoint=run, step=2)) == 2


def test_runs_from_before_the_switches_count_as_full(run):
    path = run / ".hydra" / "config.yaml"
    config = load_from_yaml(path)
    del config.model["use_target_aware_embedding"], config.model["use_qassmax"]
    save_as_yaml(config, path)
    workflow.restore("full", 3, run)
    with pytest.raises(ValueError, match="not a no_qassmax run"):
        workflow.restore("no_qassmax", 3, run)


def test_needle_uses_one_forward_pass(run, monkeypatch):
    def small_needle(name):
        return load_data(name, n_negative=[4, 8])

    monkeypatch.setattr(workflow, "load_data", small_needle)
    predictions = train_apply("full", "needle", seed=3, checkpoint=run)
    assert [(p.table_id, p.split_seed) for p in predictions] == [("4", 0), ("8", 0)]
    model, _ = workflow.restore("full", 3, run)
    expected = predict_proba(model.eval(), needle_table(8), n_orders=1)
    torch.testing.assert_close(predictions[1].proba, expected)


def test_rejects_unknown_names_and_overrides_for_a_checkpoint():
    with pytest.raises(ValueError, match="Unknown method"):
        train_apply("both_off")
    with pytest.raises(ValueError, match="Unknown dataset"):
        train_apply(dataset="prior")
    with pytest.raises(ValueError, match="overrides only"):
        train_apply(checkpoint="runs/full/seed_42", overrides=["model=tiny"])


def test_train_makes_the_same_run_as_scripts_train(run, tmp_path):
    from configs.run import run as run_config
    from configs.run import set_seed

    task = zen(run_config, pre_call=set_seed, unpack_kwargs=True)
    script = tmp_path / "script"
    overrides = ["experiment=ms2", "experiment.seed=3", f"hydra.run.dir={script}"]
    launch(store[None, "train"], task, overrides=[*overrides, *TINY], version_base=None)

    def files(folder):
        return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*.ckpt"))

    assert files(run) == files(script) and len(files(run)) == 3  # step_2, step_4, last
    for name in ("step_2", "step_4"):
        ours = torch.load(run / "checkpoints" / f"{name}.ckpt", weights_only=True)
        theirs = torch.load(script / "checkpoints" / f"{name}.ckpt", weights_only=True)
        assert ours["global_step"] == theirs["global_step"]
        for key, value in ours["state_dict"].items():
            assert torch.equal(value, theirs["state_dict"][key])
        assert ours["seed"] == theirs["seed"] == 3


def test_train_works_inside_a_running_hydra_app():
    with initialize(version_base=None):
        workflow.train("no_target_embedding", 5, Path("runs/inside"), TINY)
    workflow.restore("no_target_embedding", 5, Path("runs/inside"))


def test_cli_predicts_into_the_hydra_output_folder(run, tmp_path):
    out = tmp_path / "out"
    task = zen(workflow._cli)
    overrides = ["seed=3", f"checkpoint={run.absolute()}", f"hydra.run.dir={out}"]
    launch(store[None, "train_apply"], task, overrides=overrides, version_base=None)
    saved = torch.load(out / "predictions.pt", weights_only=True)
    assert [(p["table_id"], p["split_seed"]) for p in saved] == [("31", 0), ("31", 1)]
