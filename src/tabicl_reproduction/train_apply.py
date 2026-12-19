"""train_apply(): pre-train or restore one MS2 model, then predict on a dataset.

Restore a trained run and predict on tabpfn_val or the needle tables:

    uv run python -m tabicl_reproduction.train_apply method=no_qassmax \\
        checkpoint=runs/no_qassmax/seed_42
    uv run python -m tabicl_reproduction.train_apply dataset=needle \\
        checkpoint=outputs/runs/<date>/<time> step=5000

Without checkpoint it first trains a new run with the MS2 protocol
(experiment=ms2: 10k steps, weights every 1k) into runs/<method>/seed_<seed>,
exactly like scripts/train.py. On the cluster, train with
`sbatch cluster/train.sbatch experiment=ms2 experiment.seed=<seed>
model.use_qassmax=false` and restore that run here. The predictions go to
predictions.pt in the Hydra output folder.

Methods: full, no_target_embedding and no_qassmax. The names from the task
sheet ("no target embedding", "no qassmax") work too.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from hydra_zen import builds, instantiate, save_as_yaml, store, zen

from tabicl_reproduction.baselines import result_tables
from tabicl_reproduction.data import load_data
from tabicl_reproduction.model import NanoTabICLv2
from tabicl_reproduction.results import make_table_id
from tabicl_reproduction.score import N_ORDERS, predict_proba
from tabicl_reproduction.training.evaluate import (
    load_model,
    resolve_weights_path,
    run_info,
    select_device,
)

# The switches each method turns off; all others stay on.
METHODS = {
    "full": {},
    "no_target_embedding": {"use_target_aware_embedding": False},
    "no_qassmax": {"use_qassmax": False},
}
SWITCHES = ("use_target_aware_embedding", "use_qassmax")
DATASETS = ("tabpfn_val", "needle")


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

    The same config and steps as scripts/train.py (experiment=ms2), but called
    directly, so it also works inside a running Hydra app (the command line).
    """
    import configs.store  # noqa: F401  (registers the configs)
    from configs.run import run, set_seed

    store.add_to_hydra_store(overwrite_ok=True)
    switches = [f"model.{key}=false" for key in METHODS[method]]
    options = [
        "experiment=ms2",
        *switches,
        f"experiment.seed={seed}",
        # Composing has no Hydra output folder to resolve the default run_dir.
        f"experiment.run_dir={run_dir.absolute().as_posix()}",
        *overrides,
    ]
    if GlobalHydra.instance().is_initialized():
        config = compose("train", overrides=options)
    else:
        with initialize(version_base=None):
            config = compose("train", overrides=options)

    if any((run_dir / "checkpoints").glob("*.ckpt")):
        # Checked before the config is written, which would replace the run's.
        raise FileExistsError(f"{run_dir} already has a run; resume or move it")
    # Where restore(), score.py and needle_eval look for the run's config.
    (run_dir / ".hydra").mkdir(parents=True, exist_ok=True)
    save_as_yaml(config, run_dir / ".hydra" / "config.yaml")
    zen(run, pre_call=set_seed, unpack_kwargs=True)(config)


def restore(
    method: str, seed: int, run_dir: Path, step: int | None = None
) -> tuple[NanoTabICLv2, int]:
    """The run's weights at step (default: the last step) and its max_classes.

    Refuses a run of another method or seed, and weights from another step
    (e.g. the last weights of a run that stopped early).
    """
    info = run_info(run_dir)
    config = info.config
    for key in SWITCHES:
        # Runs from before a switch existed had that part on.
        trained, wanted = config.model.get(key, True), key not in METHODS[method]
        if trained != wanted:
            raise ValueError(f"{run_dir} has model.{key}={trained}, not a {method} run")
    if info.seed != seed:
        raise ValueError(f"{run_dir} was trained with seed {info.seed}, not {seed}")

    last = info.total_steps
    step = last if step is None else step
    weights = f"step_{step}"
    if step == last and not resolve_weights_path(run_dir, weights).exists():
        weights = "model"  # a run without save_every: the final weights
    model = instantiate(config.model)
    saved_step = load_model(model, run_dir, weights)
    if saved_step != step:
        raise ValueError(f"{run_dir} {weights} is from step {saved_step}, not {step}")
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
    out_dir: str,
    method: str = "full",
    dataset: str = "tabpfn_val",
    seed: int = 42,
    step: int | None = None,
    checkpoint: str | None = None,
    device: str = "auto",
    overrides: list[str] | None = None,
) -> None:
    """Command line: train_apply() and save the predictions to out_dir."""
    predictions = train_apply(
        method,
        dataset,
        seed=seed,
        step=step,
        checkpoint=checkpoint,
        overrides=overrides or (),
        device=device,
    )
    out = Path(out_dir) / "predictions.pt"
    torch.save([asdict(p) for p in predictions], out)
    print(f"Saved predictions for {len(predictions)} tables to {out}")


# The Hydra output folder is a config field, so this module never imports Hydra's
# runtime. Hydra's default run folder is changed by configs.store (see main()).
store(
    builds(_cli, populate_full_signature=True, out_dir="${hydra:runtime.output_dir}"),
    name="train_apply",
)


def main() -> None:
    import configs.store  # noqa: F401  (registers the configs, Hydra's run folder)
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))  # WANDB_* from .env, for a new run
    store.add_to_hydra_store(overwrite_ok=True)
    zen(_cli).hydra_main(config_name="train_apply", config_path=None, version_base=None)


if __name__ == "__main__":
    main()
