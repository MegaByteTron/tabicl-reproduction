import json
from functools import partial

import pandas as pd
import pytest
import torch
from hydra_zen import instantiate, launch, load_from_yaml, store, zen
from hydra_zen.third_party.pydantic import pydantic_parser
from ml_project_template.config import pre_call

from tabicl_reproduction.training import (
    load_model,
    stores,  # noqa: F401  (registers configs)
)
from tabicl_reproduction.training.train import main, set_seed
from tabicl_reproduction.training.trainer import Trainer

TINY_RUN = [
    "model=tiny",
    "~evaluator",  # tabpfn_val would download from OpenML
    "epochs=2",
    "steps_per_epoch=2",
    "accum_steps=2",
    "data.n_samples=64",
    "data.max_samples=null",
    "data.max_features=4",
    "log_every=1",
]


@pytest.fixture(scope="module", autouse=True)
def hydra_store():
    store.add_to_hydra_store(overwrite_ok=True)


def run_cli(tmp_path, *overrides: str):
    # Same wrapping as the template's run(), without reading sys.argv.
    task = zen(
        main,
        pre_call=partial(pre_call, seed_fn=set_seed),
        resolve_pre_call=False,
        instantiation_wrapper=pydantic_parser,
    )
    return launch(
        store[None, "root"],
        task,
        overrides=[*TINY_RUN, f"hydra.run.dir={tmp_path}", *overrides],
        version_base=None,
    )


@pytest.mark.parametrize("root", ["root", "eval_root"])
@pytest.mark.parametrize("preset", ["paper", "small", "tiny"])
@pytest.mark.parametrize("enabled", [True, False])
def test_target_aware_embedding_model_config(tmp_path, root, preset, enabled):
    def check_override(cfg):
        assert cfg.model.use_target_aware_embedding is enabled

    overrides = [f"model={preset}", f"hydra.run.dir={tmp_path}"]
    if not enabled:
        overrides.append("model.use_target_aware_embedding=false")
    launch(
        store[None, root],
        check_override,
        overrides=overrides,
        version_base=None,
    )
    saved = load_from_yaml(tmp_path / ".hydra" / "config.yaml")
    assert saved.model.use_target_aware_embedding is enabled
    if preset == "tiny":
        assert instantiate(saved.model).use_target_aware_embedding is enabled
        del saved.model["use_target_aware_embedding"]
        assert instantiate(saved.model).use_target_aware_embedding is True


def test_cli_run_writes_metrics_checkpoints_and_config(tmp_path):
    run_cli(tmp_path)

    metrics = pd.read_json(tmp_path / "metrics.jsonl", lines=True)
    assert metrics["step"].max() == 4
    assert {"train/loss", "time/data", "epoch/loss"} <= set(metrics.columns)
    assert (tmp_path / "last.pt").exists() and (tmp_path / "model.pt").exists()
    assert (tmp_path / ".hydra" / "config.yaml").exists()
    weights = torch.load(tmp_path / "model.pt", weights_only=True)
    assert (weights["step"], weights["seed"]) == (4, 0)
    info = json.loads((tmp_path / "run.json").read_text())
    assert info["seed"] == 0 and info["status"] == "finished" and info["epoch"] == 2
    assert info["num_workers"] == 0


def test_cli_turns_qassmax_off(tmp_path):
    run_cli(tmp_path, "model.use_qassmax=false", "epochs=1", "steps_per_epoch=1")
    config = load_from_yaml(tmp_path / ".hydra" / "config.yaml")
    assert config.model.use_qassmax is False
    weights = torch.load(tmp_path / "model.pt", weights_only=True)["model"]
    assert not any("ssmax_layer" in name for name in weights)
    # The scoring path: rebuild the model from the saved config, then load.
    assert load_model(instantiate(config.model), tmp_path, "model") == 1


def test_new_run_refuses_a_used_folder(tmp_path):
    run_cli(tmp_path, "epochs=1", "steps_per_epoch=1")
    with pytest.raises(FileExistsError, match="already has a run"):
        run_cli(tmp_path, "epochs=1", "steps_per_epoch=1")


def test_stopped_and_resumed_run_matches_an_uninterrupted_one(tmp_path, monkeypatch):
    # Steps of 2 tables; the stop comes in the middle of step 2. Bit-exact
    # resume needs no DataLoader workers and a CPU.
    exact = ("save_every=1", "data.num_workers=0", "device=cpu")
    train_step = Trainer.train_step

    def stop_after_three_tables(self, table):
        loss = train_step(self, table)
        if self.tables_seen == 3:
            self.stop_requested = True
        return loss

    with monkeypatch.context() as patch:
        patch.setattr(Trainer, "train_step", stop_after_three_tables)
        run_cli(tmp_path / "stopped", *exact)
    run_cli(tmp_path / "stopped", *exact, f"resume={tmp_path / 'stopped'}")
    run_cli(tmp_path / "plain", *exact)

    for step in range(1, 5):
        resumed = torch.load(
            tmp_path / "stopped" / f"step_{step}.pt", weights_only=True
        )["model"]
        plain = torch.load(tmp_path / "plain" / f"step_{step}.pt", weights_only=True)[
            "model"
        ]
        for key in plain:
            assert torch.equal(resumed[key], plain[key]), (step, key)


def test_resume_refuses_other_settings_but_not_more_epochs(tmp_path):
    run_cli(tmp_path / "first", "epochs=1")
    resume = f"resume={tmp_path / 'first'}"
    with pytest.raises(ValueError, match="other optimizer"):
        run_cli(tmp_path / "second", resume, "optimizer.lr=0.002")
    run_cli(tmp_path / "third", resume, "epochs=2", "data.num_workers=0")


def test_cli_resume(tmp_path):
    run_cli(tmp_path / "first", "epochs=1")
    run_cli(tmp_path / "second", f"resume={tmp_path / 'first'}")

    metrics = pd.read_json(tmp_path / "second" / "metrics.jsonl", lines=True)
    assert metrics["step"].min() > 2  # continued after the first run's 2 steps


@pytest.mark.parametrize(
    "group", ["optimizer=adamw", "optimizer=muon", "scheduler=warmup_cosine"]
)
def test_every_option_runs(tmp_path, group):
    run_cli(tmp_path, group, "epochs=1")
    assert (tmp_path / "model.pt").exists()


def test_resume_with_workers_does_not_repeat_tables(tmp_path):
    # Tables come from DataLoader workers, as on the cluster.
    options = ("data.num_workers=2", "data.max_features=50", "steps_per_epoch=4")
    run_cli(tmp_path / "first", "epochs=1", *options)
    run_cli(tmp_path / "resumed", f"resume={tmp_path / 'first'}", *options)

    def prior_stats(run):
        metrics = pd.read_json(tmp_path / run / "metrics.jsonl", lines=True)
        rows = metrics.dropna(subset=["prior/n_features"])
        return rows.filter(like="prior/").head(4).to_numpy().tolist()

    # The resumed run continues with new tables, not the first run's again.
    assert prior_stats("resumed") != prior_stats("first")
