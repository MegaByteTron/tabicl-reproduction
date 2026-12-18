"""Evaluate a checkpoint. See src/tabicl_reproduction/training/README.md.

uv run python -m scripts.evaluate model=small checkpoint=<run dir>
"""

import configs.store  # noqa: F401  (registers the configs)
from dotenv import find_dotenv, load_dotenv
from hydra_zen import store, zen

from tabicl_reproduction.training.evaluate import evaluate


def main() -> None:
    load_dotenv(find_dotenv(usecwd=True))
    store.add_to_hydra_store()
    zen(evaluate).hydra_main(
        config_name="evaluate", config_path=None, version_base=None
    )


if __name__ == "__main__":
    main()
