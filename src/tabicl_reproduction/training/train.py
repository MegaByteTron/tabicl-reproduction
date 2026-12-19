"""Training entry point.

Locally:      python scripts/train.py model=tiny
On the GPU:   ... cfg/job=gpu_2h          (submits a SLURM job, see cluster/)
Resume:       ... resume=<old run dir>
"""

import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ml_project_template.config import run
from ml_project_template.utils import get_output_dir
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from tabicl_reproduction.model import NanoTabICLv2
from tabicl_reproduction.training.checkpoint import Checkpointer
from tabicl_reproduction.training.configs import Run
from tabicl_reproduction.training.evaluator import Evaluator
from tabicl_reproduction.training.metrics import MetricsLogger
from tabicl_reproduction.training.trainer import Trainer

# Settings a resumed run must keep. Device, workers, logging and epochs (to
# extend a run) may change.
FIXED_SETTINGS = (
    "model",
    "data",
    "criterion",
    "optimizer",
    "scheduler",
    "steps_per_epoch",
    "accum_steps",
    "clip_norm",
    "precision",
    "save_every",
)


def fixed_settings(config: DictConfig) -> dict:
    """The FIXED_SETTINGS of a run's config, resolved to plain values."""
    settings = OmegaConf.to_container(
        OmegaConf.masked_copy(config, list(FIXED_SETTINGS)), resolve=True
    )
    assert isinstance(settings, dict)
    for key in ("num_workers", "prefetch_factor"):  # follow the job's CPUs
        settings["data"].pop(key, None)
    return settings


def set_seed(seed: int) -> None:
    # The prior draws from the global numpy and torch generators.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(
    cfg: Run,
    model: NanoTabICLv2,
    criterion: nn.Module,
    optimizer: Callable[..., Optimizer],
    scheduler: Callable[..., LRScheduler],
    # Any, not Iterable: the CLI's pydantic parser would call iter(data) before
    # this function runs, so DataLoader workers would be seeded before resume
    # restores the random state, and a resumed run would repeat its tables.
    data: Any,
    evaluator: Callable[..., Evaluator] | None = None,
    device: str = "auto",
    epochs: int = 10,
    steps_per_epoch: int = 100,
    accum_steps: int = 8,
    clip_norm: float | None = 1.0,
    precision: str = "auto",
    log_every: int = 10,
    checkpoint_every_min: float = 20.0,
    monitor: str = "eval/log_loss",
    resume: str | None = None,
    out_dir: str | None = None,
    save_every: int = 0,
    *,
    zen_cfg: DictConfig | None = None,
) -> Trainer:
    """Train a model on the prior; every argument is a config field.

    One epoch = steps_per_epoch optimizer steps of accum_steps tables each,
    followed by evaluation and a checkpoint. save_every > 0 also saves the
    weights every save_every steps as step_<N>.pt. zen_cfg is the whole
    config, filled in by hydra_zen; a resume must keep its FIXED_SETTINGS.
    """
    out_dir_path = Path(out_dir) if out_dir is not None else get_output_dir()
    if resume is None and any(out_dir_path.glob("*.pt")):
        # A second run would overwrite this run's weights.
        raise FileExistsError(f"{out_dir_path} already has a run; resume or move it")
    # Faster float32 matmuls on Ampere+ GPUs with negligible precision loss.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    built_optimizer = optimizer(model.parameters())
    trainer = Trainer(
        model,
        built_optimizer,
        criterion,
        device=None if device == "auto" else device,
        scheduler=scheduler(built_optimizer, total_steps=epochs * steps_per_epoch),
        accum_steps=accum_steps,
        clip_norm=clip_norm,
        precision=precision,
    )
    checkpointer = Checkpointer(
        out_dir_path,
        checkpoint_every_min,
        monitor=monitor,
        save_every=save_every,
        seed=cfg.seed,
        settings=None if zen_cfg is None else fixed_settings(zen_cfg),
    )
    if resume is not None:
        checkpointer.load(trainer, resume)
        print(f"Resumed from {resume} at step {trainer.step}, epoch {trainer.epoch}")
    checkpointer.install_signal_handlers(trainer)

    logger = MetricsLogger(out_dir_path)
    logger.write_run_info(
        commit=cfg.commit,
        seed=cfg.seed,
        resumed_from=resume,
        device=str(trainer.device),
        # The number of prior workers changes which tables a seed gives.
        num_workers=getattr(data, "num_workers", None),
    )
    print(f"Writing checkpoints and metrics to {out_dir_path}")

    status = trainer.fit(
        data,
        n_epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        evaluator=None if evaluator is None else evaluator(model, trainer.device),
        logger=logger,
        checkpointer=checkpointer,
        log_every=log_every,
    )
    logger.finish(
        end_time=time.strftime("%Y-%m-%d %H:%M:%S"),
        status=status,
        step=trainer.step,
        epoch=trainer.epoch,
        signal=trainer.stop_reason,
    )
    return trainer


def cli() -> None:
    # Registering the configs is kept out of import time, as in the template.
    import tabicl_reproduction.cluster.jobs  # noqa: F401  (cfg/job presets)
    from tabicl_reproduction.training import stores  # noqa: F401

    run(main, seed_fn=set_seed)
