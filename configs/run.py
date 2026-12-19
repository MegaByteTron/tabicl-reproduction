"""The function that runs a composed `train` config (scripts.train, train_apply)."""

from typing import Any

import lightning as L
from omegaconf import DictConfig, OmegaConf

from tabicl_reproduction.training.train import train


def set_seed(zen_cfg: DictConfig) -> None:
    """zen pre_call: seed before the model is built, so its initial weights
    depend on experiment.seed (train() seeds again, after instantiation)."""
    L.seed_everything(zen_cfg.experiment.seed)


def run(zen_cfg: DictConfig, **fields: Any) -> None:
    """train() with the resolved config added, so W&B and hparams.yaml show it."""
    config = OmegaConf.to_container(zen_cfg, resolve=True)
    assert isinstance(config, dict)
    fields.pop("_target_")  # the root config's own target, not a train() argument
    train(**fields, config=config)  # ty: ignore[invalid-argument-type]
