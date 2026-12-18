"""Train a model. See src/tabicl_reproduction/training/README.md.

uv run python -m scripts.train model=tiny experiment.max_steps=100
"""

from typing import Any

import configs.store  # noqa: F401  (registers the configs)
from dotenv import find_dotenv, load_dotenv
from hydra_zen import store, zen
from omegaconf import DictConfig, OmegaConf

from tabicl_reproduction.training.train import train


def run(zen_cfg: DictConfig, **fields: Any) -> None:
    """train() with the resolved config added, so W&B and hparams.yaml show it."""
    config = OmegaConf.to_container(zen_cfg, resolve=True)
    assert isinstance(config, dict)
    fields.pop("_target_")  # the root config's own target, not a train() argument
    train(**fields, config=config)  # ty: ignore[invalid-argument-type]


def main() -> None:
    load_dotenv(find_dotenv(usecwd=True))  # WANDB_* from .env
    store.add_to_hydra_store()
    zen(run, unpack_kwargs=True).hydra_main(
        config_name="train", config_path=None, version_base=None
    )


if __name__ == "__main__":
    main()
