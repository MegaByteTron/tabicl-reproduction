"""The hydra-zen configs: every preset composes and instantiates, no network."""

import subprocess
import sys
from pathlib import Path

import configs.store  # noqa: F401  (registers the configs)
import pytest
import schedulefree
import torch
from hydra import compose, initialize
from hydra.core.config_store import ConfigStore
from hydra.core.global_hydra import GlobalHydra
from hydra_zen import instantiate, store
from omegaconf import OmegaConf

from tabicl_reproduction.model import NanoTabICLv2
from tabicl_reproduction.training.train import Experiment

ROOT = Path(__file__).resolve().parent.parent
GROUPS = {
    "model": ["paper", "small", "tiny"],
    "optimizer": ["adamw_sf", "adamw", "muon"],
    "scheduler": ["constant", "warmup_cosine"],
    "evaluator": ["tabpfn_val", "none"],
    "logger": ["wandb", "none"],
    "trainer": ["default"],
    "data": ["prior"],
    "experiment": ["default", "ms2"],
}


@pytest.fixture(autouse=True)
def hydra_store(monkeypatch):
    # No WANDB_MODE=online from the developer's shell; every test starts clean.
    monkeypatch.delenv("WANDB_MODE", raising=False)
    store.add_to_hydra_store(overwrite_ok=True)
    GlobalHydra.instance().clear()
    yield
    GlobalHydra.instance().clear()


def make_cfg(root: str = "train", *overrides: str):
    with initialize(version_base=None, config_path=None):
        return compose(config_name=root, overrides=list(overrides))


def test_groups_are_registered():
    repo = ConfigStore.instance().repo
    for group, names in GROUPS.items():
        assert {n.removesuffix(".yaml") for n in repo[group]} == set(names)


def test_no_cluster_groups():
    # In a fresh process: other tests may register cluster presets in this one.
    code = "import configs.store; from hydra_zen import store; print(*store.groups)"
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True
    )
    groups = set(result.stdout.split())
    assert groups >= set(GROUPS) and not groups & {"cfg", "job", "cfg/job"}


@pytest.mark.parametrize("group", ["model", "optimizer", "scheduler", "logger"])
def test_every_preset_composes_into_train(group):
    for name in GROUPS[group]:
        cfg = make_cfg("train", f"{group}={name}")
        assert cfg[group] is not None or name == "none"


def test_models_instantiate():
    sizes = {}
    for name in GROUPS["model"]:
        model = instantiate(make_cfg("train", f"model={name}").model)
        assert isinstance(model, NanoTabICLv2)
        sizes[name] = sum(p.numel() for p in model.parameters())
    assert sizes["tiny"] < sizes["small"] < sizes["paper"]


@pytest.mark.parametrize("name", GROUPS["optimizer"])
@pytest.mark.parametrize("scheduler", GROUPS["scheduler"])
def test_optimizer_and_scheduler_partials_build(name, scheduler):
    cfg = make_cfg("train", "model=tiny", f"optimizer={name}", f"scheduler={scheduler}")
    model = instantiate(cfg.model)
    optimizer = instantiate(cfg.optimizer)(model.parameters())
    assert isinstance(optimizer, torch.optim.Optimizer)
    if name == "adamw_sf":
        assert isinstance(optimizer, schedulefree.AdamWScheduleFree)
        # hydra_convert="all": plain lists, not OmegaConf ListConfig, in the state.
        assert type(optimizer.param_groups[0]["betas"]) is list
    instantiate(cfg.scheduler)(optimizer, total_steps=100)


def test_experiment_defaults():
    cfg = make_cfg("train", "experiment.run_dir=somewhere")
    experiment = instantiate(cfg.experiment)
    assert isinstance(experiment, Experiment)
    assert experiment.max_steps == 1000 and experiment.accum_steps == 2
    assert experiment.run_dir == "somewhere"
    # Unresolved: Hydra's output folder is only known once a job runs.
    assert "run_dir: ${hydra:runtime.output_dir}" in OmegaConf.to_yaml(
        make_cfg("train")
    )
    assert cfg.model.max_classes == cfg.data.max_classes == 10
    assert cfg.logger.mode == "disabled"  # no W&B traffic unless asked for


def test_group_size_default_and_benchmark_splits():
    cfg = make_cfg("train")
    assert cfg.data.group_size == 4
    # 4 x 2 keeps 8 tables per update; each benchmark pair is 8 as well.
    assert cfg.data.group_size * cfg.experiment.accum_steps == 8
    for group_size, accum_steps in [(1, 8), (2, 4), (4, 2), (8, 1)]:
        cfg = make_cfg(
            "train",
            f"data.group_size={group_size}",
            f"experiment.accum_steps={accum_steps}",
        )
        assert cfg.data.group_size * cfg.experiment.accum_steps == 8
    # ms2 inherits both until the benchmark decides.
    ms2 = make_cfg("train", "experiment=ms2")
    assert (ms2.data.group_size, ms2.experiment.accum_steps) == (4, 2)


def test_trainer_partial_exposes_precision():
    trainer = instantiate(make_cfg("train", "trainer.accelerator=cpu").trainer)
    assert trainer.keywords["precision"] == "auto"
    assert trainer.keywords["accelerator"] == "cpu"


def test_none_options_instantiate_to_none():
    cfg = make_cfg("train")
    assert instantiate(cfg.evaluator) is None
    assert instantiate(make_cfg("train", "logger=none").logger) is None


def test_wandb_mode_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "offline")
    assert make_cfg("train").logger.mode == "offline"


def test_prior_workers_follow_slurm_cpus(monkeypatch):
    assert make_cfg("train").data.num_workers == 0
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    assert make_cfg("train").data.num_workers == 8


def test_evaluate_root_needs_a_checkpoint():
    cfg = make_cfg("evaluate")
    assert OmegaConf.is_missing(cfg, "checkpoint")
    assert cfg.weights == "best" and cfg.evaluator.max_classes == 10


def test_ms2_preset_is_the_default_with_the_ms2_protocol():
    cfg = make_cfg("train", "experiment=ms2")
    experiment = instantiate(cfg.experiment, run_dir="somewhere")
    assert isinstance(experiment, Experiment)
    # Same budget for every variant, weights every 1k steps, no selection.
    assert (experiment.max_steps, experiment.save_every) == (10_000, 1000)
    assert experiment.eval_every_n_steps == experiment.checkpoint_every_n_steps == 1000
    assert instantiate(cfg.evaluator) is None  # nothing is chosen on tabpfn_val
    # Everything else is the default experiment.
    default = instantiate(make_cfg("train").experiment, run_dir="somewhere")
    changed = {"max_steps", "save_every", "eval_every_n_steps"}
    changed |= {"checkpoint_every_n_steps"}
    for field in Experiment.__dataclass_fields__:
        if field not in changed:
            assert getattr(experiment, field) == getattr(default, field), field
    # The run folder is still Hydra's output folder.
    assert "run_dir: ${hydra:runtime.output_dir}" in OmegaConf.to_yaml(
        make_cfg("train", "experiment=ms2")
    )
