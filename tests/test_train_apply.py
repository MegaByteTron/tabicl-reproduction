import shutil
from functools import partial
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize
from hydra_zen import launch, load_from_yaml, save_as_yaml, store, zen
from hydra_zen.third_party.pydantic import pydantic_parser
from ml_project_template.config import pre_call

from tabicl_reproduction import train_apply as workflow
from tabicl_reproduction.data import TableSample, load_data
from tabicl_reproduction.data.needle import needle_table
from tabicl_reproduction.results import compute_metrics
from tabicl_reproduction.score import predict_proba
from tabicl_reproduction.train_apply import train_apply
from tabicl_reproduction.training.train import main, set_seed

# A 2-step run that takes about a second on a CPU.
TINY = (
    "model=tiny",
    "epochs=1",
    "steps_per_epoch=2",
    "accum_steps=1",
    "save_every=1",
    "data.n_samples=24",
    "data.max_samples=null",
    "data.max_features=3",
    "data.num_workers=0",
    "device=cpu",
    "precision=fp32",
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
    # The run saves the git commit, and tmp_path is no git repo.
    monkeypatch.setattr("ml_project_template.config.git_commit_hash", lambda: "abc")
    monkeypatch.setattr(workflow, "git_commit_hash", lambda: "abc")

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


def test_protocol_is_the_ms2_run():
    store.add_to_hydra_store(overwrite_ok=True)
    with initialize(version_base=None):
        cfg = compose("root", overrides=list(workflow.PROTOCOL))
    assert (cfg.epochs * cfg.steps_per_epoch, cfg.save_every) == (10_000, 1000)
    # The rest comes from the root defaults: small model, MS1 optimizer, no evaluator.
    assert (cfg.model.embed_dim, cfg.model.icl_num_blocks) == (96, 4)
    assert (cfg.optimizer.lr, cfg.optimizer.warmup_steps) == (1e-3, 200)
    assert (cfg.accum_steps, cfg.clip_norm, cfg.evaluator) == (8, 1.0, None)


def test_trains_then_restores_the_same_predictions():
    fresh = train_apply("no qassmax", seed=3, overrides=TINY)
    run_dir = Path("runs/no_qassmax/seed_3")
    assert sorted(p.name for p in run_dir.glob("step_*.pt")) == [
        "step_1.pt",
        "step_2.pt",
    ]
    config = load_from_yaml(run_dir / ".hydra" / "config.yaml")
    assert (config.cfg.seed, config.model.use_qassmax) == (3, False)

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


def test_restore_checks_method_seed_and_step(run):
    with pytest.raises(ValueError, match="not a no_target_embedding run"):
        workflow.restore("no_target_embedding", 3, run)
    with pytest.raises(ValueError, match="seed 3, not 4"):
        workflow.restore("full", 4, run)
    with pytest.raises(FileNotFoundError):
        workflow.restore("full", 3, run, step=5)

    first, _ = workflow.restore("full", 3, run, step=1)
    last, max_classes = workflow.restore("full", 3, run)
    assert max_classes == 10
    assert any(
        not torch.equal(a, b)
        for a, b in zip(first.parameters(), last.parameters(), strict=True)
    )

    # The model.pt of a run that stopped after step 1 of 2.
    (run / "step_2.pt").unlink()
    shutil.copy(run / "step_1.pt", run / "model.pt")
    with pytest.raises(ValueError, match="from step 1, not 2"):
        workflow.restore("full", 3, run)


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


def test_train_matches_scripts_train(run, tmp_path):
    # scripts/train.py goes through the template's run(), like this launch.
    task = zen(
        main,
        pre_call=partial(pre_call, seed_fn=set_seed),
        resolve_pre_call=False,
        instantiation_wrapper=pydantic_parser,
    )
    script = tmp_path / "script"
    overrides = [*workflow.PROTOCOL, "cfg.seed=3", f"hydra.run.dir={script}", *TINY]
    launch(store[None, "root"], task, overrides=overrides, version_base=None)
    for step in (1, 2):
        ours = torch.load(run / f"step_{step}.pt", weights_only=True)["model"]
        theirs = torch.load(script / f"step_{step}.pt", weights_only=True)["model"]
        for key in ours:
            assert torch.equal(ours[key], theirs[key]), (step, key)


def test_train_works_inside_a_running_hydra_app():
    with initialize(version_base=None):
        workflow.train("no_target_embedding", 5, Path("runs/inside"), TINY)
    workflow.restore("no_target_embedding", 5, Path("runs/inside"))


def test_cli_predicts_and_can_be_a_slurm_job(run, tmp_path):
    out = tmp_path / "out"
    task = zen(workflow._cli, instantiation_wrapper=pydantic_parser)
    overrides = ["seed=3", f"checkpoint={run.absolute()}", f"hydra.run.dir={out}"]
    launch(
        store[None, "train_apply_root"], task, overrides=overrides, version_base=None
    )
    saved = torch.load(out / "predictions.pt", weights_only=True)
    assert [(p["table_id"], p["split_seed"]) for p in saved] == [("31", 0), ("31", 1)]

    import tabicl_reproduction.cluster.jobs  # noqa: F401  (cfg/job presets)

    store.add_to_hydra_store(overwrite_ok=True)
    with initialize(version_base=None):
        cfg = compose("train_apply_root", overrides=["cfg/job=gpu_2h"])
    assert cfg.cfg.job._target_.endswith("StoppableJob")
