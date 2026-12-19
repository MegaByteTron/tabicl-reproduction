"""Train a model. See src/tabicl_reproduction/training/README.md.

uv run python -m scripts.train model=tiny experiment.max_steps=100
"""

import configs.store  # noqa: F401  (registers the configs)
from configs.run import run, set_seed
from dotenv import find_dotenv, load_dotenv
from hydra_zen import store, zen


def main() -> None:
    load_dotenv(find_dotenv(usecwd=True))  # WANDB_* from .env
    store.add_to_hydra_store()
    zen(run, pre_call=set_seed, unpack_kwargs=True).hydra_main(
        config_name="train", config_path=None, version_base=None
    )


if __name__ == "__main__":
    main()
