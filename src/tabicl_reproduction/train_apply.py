"""train_apply(): pre-train or restore one MS2 model, then predict on a dataset.

Restore a trained run and predict on tabpfn_val or the needle tables:

    uv run python -m tabicl_reproduction.train_apply method=no_qassmax \\
        checkpoint=runs/no_qassmax/seed_42
    uv run python -m tabicl_reproduction.train_apply dataset=needle \\
        checkpoint="$PWD/runs/full/seed_42" cfg/job=gpu_2h   # as a SLURM job

Without checkpoint it first trains a new run with the MS2 protocol (10k
steps, weights every 1k) into runs/<method>/seed_<seed>, exactly like
scripts/train.py. The predictions go to predictions.pt in the Hydra output
folder.

Methods: full, no_target_embedding and no_qassmax. The names from the task
sheet ("no target embedding", "no qassmax") work too.
"""

import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from hydra_zen import builds, instantiate, load_from_yaml, save_as_yaml, store, zen
from hydra_zen.third_party.pydantic import pydantic_parser
from ml_project_template.config import run
from ml_project_template.utils import get_output_dir, git_commit_hash

from tabicl_reproduction.baselines import result_tables
from tabicl_reproduction.data import load_data
from tabicl_reproduction.model import NanoTabICLv2
from tabicl_reproduction.results import make_table_id
from tabicl_reproduction.score import N_ORDERS, predict_proba
from tabicl_reproduction.training import stores  # noqa: F401  (registers configs)
from tabicl_reproduction.training.checkpoint import load_model
from tabicl_reproduction.training.configs import Run, RunConfig
from tabicl_reproduction.training.train import main, set_seed
from tabicl_reproduction.training.trainer import select_device

# The switches each method turns off; all others stay on.
METHODS = {
    "full": {},
    "no_target_embedding": {"use_target_aware_embedding": False},
    "no_qassmax": {"use_qassmax": False},
}
SWITCHES = ("use_target_aware_embedding", "use_qassmax")
DATASETS = ("tabpfn_val", "needle")
# The MS2 training protocol; everything else is the root config's default.
PROTOCOL = ("epochs=10", "steps_per_epoch=1000", "save_every=1000")


@dataclass
class TablePrediction:
    """Class probabilities for the test rows of one table, in their order.

    Column j of proba is class j of y_test (labels are encoded as 0, 1, ...).
    """

    table_id: str
    split_seed: int
    y_test: torch.Tensor
    proba: torch.Tensor


def train(method: str, seed: int, run_dir: Path, overrides: Sequence[str] = ()) -> None:
    """Pre-train a new run into run_dir with the MS2 protocol.

    The same config and steps as scripts/train.py, but called directly, so it
    also works inside a running Hydra app (the command line below).
    """
    store.add_to_hydra_store(overwrite_ok=True)
    switches = [f"model.{key}=false" for key in METHODS[method]]
    options = [
        *PROTOCOL,
        *switches,
        f"cfg.seed={seed}",
        f"out_dir={run_dir.absolute().as_posix()}",
        *overrides,
    ]
    if GlobalHydra.instance().is_initialized():
        config = compose("root", overrides=options)
    else:
        with initialize(version_base=None):
            config = compose("root", overrides=options)
    config.cfg.commit = git_commit_hash()  # as the template's run() does

    set_seed(seed)
    zen(main, instantiation_wrapper=pydantic_parser)(config)
    # Where restore() and score.py look for the run's config.
    (run_dir / ".hydra").mkdir(exist_ok=True)
    save_as_yaml(config, run_dir / ".hydra" / "config.yaml")


def restore(
    method: str, seed: int, run_dir: Path, step: int | None = None
) -> tuple[NanoTabICLv2, int]:
    """The run's weights at step (default: the last step) and its max_classes.

    Refuses a run of another method or seed, and weights from another step
    (e.g. the model.pt of a run that stopped early).
    """
    config = load_from_yaml(run_dir / ".hydra" / "config.yaml")
    for key in SWITCHES:
        # Runs from before a switch existed had that part on.
        trained, wanted = config.model.get(key, True), key not in METHODS[method]
        if trained != wanted:
            raise ValueError(f"{run_dir} has model.{key}={trained}, not a {method} run")
    if config.cfg.seed != seed:
        raise ValueError(
            f"{run_dir} was trained with seed {config.cfg.seed}, not {seed}"
        )

    last = config.epochs * config.steps_per_epoch
    step = last if step is None else step
    path = run_dir / f"step_{step}.pt"
    if not path.exists() and step == last:
        path = run_dir / "model.pt"  # runs without save_every
    model = instantiate(config.model)
    saved_step = load_model(model, path)
    if saved_step != step:
        raise ValueError(f"{path} is from step {saved_step}, not {step}")
    return model, config.model.max_classes


def predict(
    model: NanoTabICLv2, dataset: str, max_classes: int
) -> list[TablePrediction]:
    """Predict every table of dataset that has 2 to max_classes classes."""
    if dataset == "tabpfn_val":
        # The same tables and splits as the baselines and score.py.
        splits = [(i["split_seed"], t) for i, t in result_tables(source="tabpfn_val")]
        n_orders = N_ORDERS
    else:
        # One forward pass, like the needle evaluation.
        splits = [(0, load_data("needle"))]
        n_orders = 1

    predictions = []
    for split_seed, tables in splits:
        for table in tables:
            n_classes = int(table.y_train.max()) + 1
            if not 2 <= n_classes <= max_classes:
                print(f"Skipping {table.dataset_id}: {n_classes} classes")
                continue
            proba = predict_proba(model, table, n_orders)
            table_id = make_table_id(dataset, table.dataset_id)
            predictions.append(
                TablePrediction(table_id, split_seed, table.y_test, proba)
            )
    return predictions


def train_apply(
    method: str = "full",
    dataset: str = "tabpfn_val",
    *,
    seed: int = 42,
    step: int | None = None,
    checkpoint: str | Path | None = None,
    overrides: Sequence[str] = (),
    device: str = "auto",
) -> list[TablePrediction]:
    """Pre-train or restore a model, then predict the test rows of dataset.

    Args:
        method: full, no_target_embedding or no_qassmax.
        dataset: tabpfn_val (2 splits, 8 column orders) or needle.
        seed: the training seed; a restored run must have it.
        step: use the weights from this step (default: the last step).
        checkpoint: a run folder to restore. None trains a new run into
            runs/<method>/seed_<seed> first (fails if that folder has a run).
        overrides: Hydra overrides for a new run, e.g. ["model=tiny"].
        device: where to predict; training uses the config's device.
    """
    method = method.replace(" ", "_")
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}, expected one of {list(METHODS)}")
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}, expected one of {DATASETS}")
    if checkpoint is None:
        checkpoint = Path("runs") / method / f"seed_{seed}"
        train(method, seed, checkpoint, overrides)
    elif overrides:
        raise ValueError("overrides only change a new run, not a checkpoint")

    model, max_classes = restore(method, seed, Path(checkpoint), step)
    model.to(select_device(device)).eval()
    return predict(model, dataset, max_classes)


def _cli(
    cfg: Run,
    method: str = "full",
    dataset: str = "tabpfn_val",
    seed: int = 42,
    step: int | None = None,
    checkpoint: str | None = None,
    device: str = "auto",
) -> None:
    predictions = train_apply(
        method, dataset, seed=seed, step=step, checkpoint=checkpoint, device=device
    )
    out = get_output_dir() / "predictions.pt"
    torch.save([asdict(p) for p in predictions], out)
    print(f"Saved predictions for {len(predictions)} tables to {out}")


store(
    builds(_cli, cfg=RunConfig, populate_full_signature=True),
    name="train_apply_root",
    hydra_defaults=["_self_", {"cfg": "base"}, {"cfg/wandb": None}, {"cfg/job": None}],
)


def cli() -> None:
    import tabicl_reproduction.cluster.jobs  # noqa: F401  (cfg/job presets)

    # A SLURM job reruns this command line, so the job finds this config too.
    sys.argv[1:1] = ["-cn", "train_apply_root"]
    run(_cli, seed_fn=set_seed)


if __name__ == "__main__":
    cli()
