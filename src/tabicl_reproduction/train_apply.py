"""Fixed-step synthetic pre-training and application to MS2 benchmarks."""

import inspect
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from hydra_zen import builds, instantiate, load_from_yaml, store
from ml_project_template.config import run
from ml_project_template.utils import get_output_dir
from omegaconf import DictConfig, OmegaConf

from tabicl_reproduction.data import BENCHMARKS, OpenMLDataset, TableSample, load_data
from tabicl_reproduction.data.loader import default_data_dir
from tabicl_reproduction.model import NanoTabICLv2
from tabicl_reproduction.results import make_table_id
from tabicl_reproduction.score import N_ORDERS, predict_proba
from tabicl_reproduction.training.checkpoint import (
    CHECKPOINT_CONFIG,
    Checkpointer,
    CheckpointPlan,
    load_model,
    save_checkpoint_config,
)
from tabicl_reproduction.training.configs import Run, RunConfig
from tabicl_reproduction.training.train import build_trainer, set_seed
from tabicl_reproduction.training.trainer import select_device

METHODS = {
    "full": {"use_target_aware_embedding": True, "use_qassmax": True},
    "no_target_embedding": {"use_target_aware_embedding": False, "use_qassmax": True},
    "no_qassmax": {"use_target_aware_embedding": True, "use_qassmax": False},
}


@dataclass
class TablePredictions:
    """One table and split, with CPU tensors in the loader's test row order.

    Probability column j corresponds to class_ids[j], an encoded training
    class. predictions contains those same class IDs. An unseen test label
    has y_true=-1. A skipped table has labels but no predictions. A failed
    table may also lack labels if loading failed.
    """

    table_id: str
    split_seed: int
    status: str
    y_true: torch.Tensor | None = None
    class_ids: torch.Tensor | None = None
    predictions: torch.Tensor | None = None
    probabilities: torch.Tensor | None = None
    error: str | None = None


@dataclass
class TrainApplyResult:
    """The resolved method, benchmark, update count, and per-table results."""

    method: str
    dataset: str
    training_step: int
    seed: int
    tables: list[TablePredictions]


type BenchmarkRows = Iterable[tuple[int, TableSample | TablePredictions]]


def _benchmark(dataset: str) -> Callable[[], BenchmarkRows]:
    if dataset == "tabpfn_val":
        if not hasattr(TableSample, "categorical_features"):
            raise RuntimeError(
                "tabpfn_val requires the corrected OpenML preprocessing "
                "from ms2-baseline-fix"
            )
        return _openml_tables
    if dataset == "needle":
        module = "tabicl_reproduction.data.needle"
        try:
            needle = import_module(module)
        except ModuleNotFoundError as error:
            if error.name != module:
                raise
            raise RuntimeError("needle requires the feat/needle-data branch") from error
        return lambda: ((0, sample) for sample in needle.NeedleDataset(seed=0))
    raise ValueError(f"Unknown dataset {dataset!r}; expected tabpfn_val or needle")


def _openml_tables() -> Iterator[tuple[int, TableSample | TablePredictions]]:
    datasets = BENCHMARKS["tabpfn_val"]
    data_dir = default_data_dir()
    for split_seed in (0, 1):
        source = OpenMLDataset(
            datasets, data_dir, max_train=2048, split_seed=split_seed
        )
        for name, dataset_id in datasets.items():
            try:
                table = source.load(name)
            except Exception as error:
                yield (
                    split_seed,
                    TablePredictions(
                        make_table_id("tabpfn_val", dataset_id),
                        split_seed,
                        "error",
                        error=f"{name}: {type(error).__name__}: {error}",
                    ),
                )
            else:
                yield split_seed, table


def _training_config(config: str | Path | DictConfig | None) -> DictConfig:
    if config is not None:
        supplied = (
            deepcopy(config)
            if isinstance(config, DictConfig)
            else load_from_yaml(config)
        )
        if not isinstance(supplied, DictConfig):
            raise ValueError("Expected a mapping for the training configuration")
        return supplied

    from tabicl_reproduction.training import stores  # noqa: F401

    store.add_to_hydra_store(overwrite_ok=True)
    if GlobalHydra.instance().is_initialized():
        return compose(config_name="root")
    with initialize(version_base=None):
        return compose(config_name="root")


def _model_options(
    config: DictConfig, flags: dict[str, bool], *, restoring: bool
) -> dict[str, Any]:
    params = inspect.signature(NanoTabICLv2).parameters
    options = {
        name: param.default
        for name, param in params.items()
        if param.default is not inspect.Parameter.empty
    }
    specified = OmegaConf.to_container(config, resolve=True)
    target = f"{NanoTabICLv2.__module__}.{NanoTabICLv2.__qualname__}"
    if not isinstance(specified, dict) or specified.pop("_target_", None) != target:
        raise ValueError("model configuration must target NanoTabICLv2")
    if set(specified) - params.keys():
        raise ValueError(f"Unknown model options: {set(specified) - params.keys()}")
    for name in params.keys() & specified.keys():
        options[name] = specified[name]
    for name, enabled in flags.items():
        if name not in params:
            if not enabled:
                raise RuntimeError(
                    f"The requested method requires the pending {name} switch"
                )
            continue
        configured = options[name]
        if type(configured) is not bool or (
            configured != enabled and (restoring or enabled)
        ):
            raise ValueError(
                f"model.{name}={configured!r} conflicts with the requested method"
            )
        options[name] = enabled
    max_classes = options.get("max_classes")
    if (
        type(max_classes) is not int
        or max_classes < 2
        or options.get("out_dim") != max_classes
    ):
        raise ValueError(
            "model requires classification logits for each configured class"
        )
    return options


def _positive_int(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _restore(
    path: Path,
    config: str | Path | DictConfig | None,
    flags: dict[str, bool],
    training_step: int | None,
    seed: int | None,
    device: str | None,
) -> tuple[NanoTabICLv2, int, int]:
    if path.is_dir():
        path /= "model.pt"
    if path.name in {"best.pt", "last.pt"}:
        raise ValueError(
            "Use model.pt or an explicitly designated fixed-step weights file"
        )
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    config_path = path.parent / CHECKPOINT_CONFIG
    if not config_path.is_file():
        raise ValueError(f"{path} lacks the saved training provenance at {config_path}")
    saved = load_from_yaml(config_path)
    if not isinstance(saved, DictConfig) or not isinstance(
        saved.get("model"), DictConfig
    ):
        raise ValueError(
            f"{config_path} must contain the saved Hydra model configuration"
        )
    options = _model_options(saved.model, flags, restoring=True)
    plan = CheckpointPlan.from_config(saved)
    if plan.seed is None:
        raise ValueError("The checkpoint's pre-training seed was not recorded")
    if seed is not None and (type(seed) is not int or seed != plan.seed):
        raise ValueError(
            f"Requested seed {seed!r} does not match the recorded seed {plan.seed}"
        )
    _validate_prior(saved, options["max_classes"])
    if config is not None:
        expected = _model_options(_training_config(config).model, flags, restoring=True)
        if expected != options:
            raise ValueError(
                "Requested model configuration does not match the checkpoint run"
            )
    step = plan.total_steps if training_step is None else training_step
    _positive_int(step, "training_step")
    model = NanoTabICLv2(**options)
    load_model(model, path, fixed_step=step, plan=plan)
    return model.to(select_device(device or "auto")).eval(), step, plan.seed


def _validate_prior(config: DictConfig, max_classes: int) -> None:
    prior_target = f"{load_data.__module__}.{load_data.__qualname__}"
    if (
        config.data.get("_target_") != prior_target
        or config.data.get("dataset") != "prior"
    ):
        raise ValueError("Pre-training requires the synthetic prior")
    prior_classes = config.data.max_classes
    if type(prior_classes) is not int or not 2 <= prior_classes <= max_classes:
        raise ValueError("data.max_classes must be supported by the model")


def train_apply(
    method: str = "full",
    dataset: str = "tabpfn_val",
    *,
    seed: int | None = None,
    config: str | Path | DictConfig | None = None,
    checkpoint: str | Path | None = None,
    training_step: int | None = None,
    device: str | None = None,
    out_dir: str | Path | None = None,
    n_orders: int = N_ORDERS,
) -> TrainApplyResult:
    """Train on the prior or restore fixed-step weights, then predict.

    Defaults come from the training Hydra config (provisionally small, seed 0,
    1,000 optimizer updates). A skipped optimizer update invalidates a run at
    that budget. For restoration, the default budget comes from the saved
    config. An explicit config constrains the restored model architecture.
    seed sets the fresh pre-training seed or checks the recorded restore seed.
    out_dir saves fresh weights and their resolved config for later restoration.
    """
    method = method.replace(" ", "_")
    if method not in METHODS:
        raise ValueError(
            f"Unknown method {method!r}; expected one of {', '.join(METHODS)}"
        )
    flags = METHODS[method]
    for name, enabled in flags.items():
        if not enabled and name not in inspect.signature(NanoTabICLv2).parameters:
            raise RuntimeError(
                f"The requested method requires the pending {name} switch"
            )

    _positive_int(n_orders, "n_orders")
    if training_step is not None:
        _positive_int(training_step, "training_step")
    tables = _benchmark(dataset)
    checkpointer = None
    if checkpoint is not None:
        if out_dir is not None:
            raise ValueError("out_dir applies to fresh pre-training")
        model, step, train_seed = _restore(
            Path(checkpoint), config, flags, training_step, seed, device
        )
        inference = nullcontext()
    else:
        cfg = _training_config(config)
        options = _model_options(cfg.model, flags, restoring=False)
        _validate_prior(cfg, options["max_classes"])
        if cfg.resume is not None:
            raise ValueError("Fresh pre-training requires resume=null")
        _positive_int(cfg.accum_steps, "accum_steps")
        step = (
            cfg.epochs * cfg.steps_per_epoch if training_step is None else training_step
        )
        _positive_int(step, "training_step")
        path = Path(out_dir) if out_dir is not None else None
        if path is not None and (
            (path / CHECKPOINT_CONFIG).exists() or (path / "model.pt").exists()
        ):
            raise FileExistsError(f"Training output already exists in {path}")
        train_seed = cfg.cfg.seed if seed is None else seed
        if type(train_seed) is not int or not 0 <= train_seed < 2**32:
            raise ValueError("seed must be an integer in 0..2**32-1")
        cfg.cfg.seed = train_seed
        cfg.device = device or cfg.device
        if training_step is not None:
            cfg.epochs, cfg.steps_per_epoch = 1, step
        cfg.evaluator = None
        for name in flags.keys() & options.keys():
            cfg.model[name] = options[name]
        plan = CheckpointPlan.from_config(cfg)
        if plan.checkpoint_steps and path is None:
            raise ValueError(
                "checkpoint_steps requires out_dir for the scheduled weights"
            )
        if path is not None:
            save_checkpoint_config(cfg, path, plan)
            checkpointer = Checkpointer(path, cfg.checkpoint_every_min, plan=plan)
        set_seed(train_seed)
        model = NanoTabICLv2(**options)
        trainer = build_trainer(
            model,
            instantiate(cfg.criterion),
            instantiate(cfg.optimizer),
            instantiate(cfg.scheduler),
            total_steps=step,
            device=cfg.device,
            accum_steps=cfg.accum_steps,
            clip_norm=cfg.clip_norm,
            precision=cfg.precision,
        )
        trainer.train_epoch(
            iter(instantiate(cfg.data)), step, checkpointer=checkpointer
        )
        updates = trainer.optimizer_updates
        if updates != step:
            raise RuntimeError(
                f"Pre-training completed {updates} optimizer updates, expected {step}"
            )
        inference = trainer.inference()
    with inference:
        if checkpointer is not None:
            checkpointer.save_model(trainer)
        results = _apply(model, dataset, tables(), n_orders)
    return TrainApplyResult(method, dataset, step, train_seed, results)


def _apply(
    model: NanoTabICLv2,
    dataset: str,
    tables: BenchmarkRows,
    n_orders: int,
) -> list[TablePredictions]:
    results = []
    for split_seed, table in tables:
        if isinstance(table, TablePredictions):
            results.append(table)
            continue
        result = TablePredictions(
            make_table_id(dataset, table.dataset_id),
            split_seed,
            "ok",
            y_true=table.y_test,
        )
        n_classes = int(table.y_train.max()) + 1
        max_classes = model.y_embed_icl.in_features
        if not 2 <= n_classes <= max_classes:
            result.status = "skipped"
            result.error = (
                f"{n_classes} training classes; model supports 2 to {max_classes}"
            )
        else:
            try:
                probabilities = predict_proba(model, table, n_orders)
                if not torch.isfinite(probabilities).all():
                    raise ValueError("non-finite probabilities")
            except Exception as error:
                result.status = "error"
                result.error = f"{type(error).__name__}: {error}"
            else:
                result.class_ids = torch.arange(n_classes)
                result.predictions = probabilities.argmax(dim=1)
                result.probabilities = probabilities
        results.append(result)
    if not results:
        raise RuntimeError(f"No tables were returned for {dataset}")
    return results


def _cli_main(
    cfg: Run,
    method: str = "full",
    dataset: str = "tabpfn_val",
    config: str | None = None,
    checkpoint: str | None = None,
    seed: int | None = None,
    training_step: int | None = None,
    device: str | None = None,
    n_orders: int = N_ORDERS,
) -> None:
    output = get_output_dir()
    result = train_apply(
        method,
        dataset,
        seed=seed,
        config=config,
        checkpoint=checkpoint,
        training_step=training_step,
        device=device,
        n_orders=n_orders,
        out_dir=output / "training" if checkpoint is None else None,
    )
    path = output / "predictions.pt"
    torch.save(asdict(result), path)
    for table in result.tables:
        if table.status != "ok":
            print(
                f"{table.table_id} (split {table.split_seed}): {table.status}: {table.error}"
            )
    print(f"Saved {len(result.tables)} table results to {path}")
    if any(table.status == "error" for table in result.tables):
        raise SystemExit(1)


def cli() -> None:
    import tabicl_reproduction.cluster.jobs  # noqa: F401
    from tabicl_reproduction.training import stores  # noqa: F401

    store(
        builds(_cli_main, cfg=RunConfig, populate_full_signature=True),
        name="train_apply_root",
        hydra_defaults=[
            "_self_",
            {"cfg": "base"},
            {"cfg/wandb": None},
            {"cfg/job": None},
        ],
    )
    sys.argv[1:1] = ["-cn", "train_apply_root"]
    run(_cli_main, seed_fn=set_seed)
