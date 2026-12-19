"""Training entry point: train() runs one experiment with Lightning.

It knows nothing about Hydra or SLURM scripts; configs/ builds its arguments
and scripts/train.py calls it. Resume with experiment.resume=<run dir or .ckpt>.
"""

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint, OnExceptionCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.plugins.environments import SLURMEnvironment
from torch import nn
from torch.utils.data import DataLoader

from tabicl_reproduction.training.callbacks import (
    EvaluatorCallback,
    RNGStateCallback,
    StepCheckpoint,
)
from tabicl_reproduction.training.module import TabICLModule


@dataclass
class Experiment:
    """Everything about a run that is not the model, optimizer, data or trainer.

    One "epoch" of Lightning is one evaluation interval of eval_every_n_steps
    optimizer steps, each of accum_steps forward passes (batches); with
    PriorDataset.group_size = G, a pass is G tables.
    """

    name: str = "run"
    seed: int = 0
    max_steps: int = 1000
    accum_steps: int = 2
    clip_norm: float | None = 1.0
    max_bad_steps: int = 10
    eval_every_n_steps: int = 100
    log_every_n_steps: int = 10
    checkpoint_every_n_steps: int = 100
    # Save the weights every N optimizer steps as checkpoints/step_<N>.ckpt, to
    # compare variants at the same steps; 0 = off.
    save_every: int = 0
    resume: str | None = None  # run directory or .ckpt file
    run_dir: str = "outputs/run"


def resolve_precision(precision: str) -> str:
    """Lightning precision string; "auto" picks bf16 when the GPU supports it."""
    if precision == "auto":
        # A100/H100/H200 support bf16; older GPUs (e.g. Quadro RTX 6000) don't.
        bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        return "bf16-mixed" if bf16 else "32-true"
    if precision == "bf16":
        return "bf16-mixed"
    if precision == "fp32":
        return "32-true"
    if precision.startswith("16"):
        raise ValueError("fp16 needs a GradScaler, which is not supported; use bf16")
    return precision


def resolve_resume(resume: str | None) -> str | None:
    """Checkpoint file to resume from.

    A run directory means its newest checkpoint: on_exception.ckpt (the run
    was stopped by SIGTERM or crashed) or last.ckpt (periodic save).
    """
    if resume is None:
        return None
    path = Path(resume)
    if not path.is_dir():
        return str(path)
    names = ("on_exception.ckpt", "last.ckpt")
    existing: list[Path] = [
        c for name in names if (c := path / "checkpoints" / name).exists()
    ]
    if not existing:
        raise FileNotFoundError(f"No on_exception.ckpt or last.ckpt in {path}")
    return str(max(existing, key=os.path.getmtime))


def train(
    experiment: Experiment,
    model: nn.Module,
    optimizer: Callable[..., Any],
    scheduler: Callable[..., Any],
    data: DataLoader,
    trainer: Callable[..., L.Trainer] | None = None,
    evaluator: Callable[..., Any] | None = None,
    logger: Callable[..., Any] | None = None,
    config: dict[str, Any] | None = None,
) -> L.Trainer:
    """Train model on data; every argument is a config field.

    optimizer, scheduler, trainer, evaluator and logger are partials (or
    classes) that this function completes: optimizer(params), scheduler(
    optimizer, total_steps=...), trainer(**lightning_kwargs), evaluator(model,
    device) and logger(save_dir=..., name=...). The trainer's precision may be
    "auto", "bf16", "fp32" or a Lightning string. config is the resolved run
    configuration for the loggers (W&B config, hparams.yaml); the caller makes it.
    """
    run_dir = Path(experiment.run_dir)
    checkpoint_dir = run_dir / "checkpoints"
    if experiment.resume is None and any(checkpoint_dir.glob("*.ckpt")):
        # A second run would overwrite this run's weights.
        raise FileExistsError(f"{run_dir} already has a run; resume or move it")
    L.seed_everything(experiment.seed)
    # Faster float32 matmuls on Ampere+ GPUs with negligible precision loss.
    torch.set_float32_matmul_precision("high")

    accum = experiment.accum_steps
    # train() does not know the data config; the prior's loader carries it.
    group_size = getattr(data.dataset, "group_size", 1)
    tables_per_update = group_size * accum

    module = TabICLModule(
        model,
        optimizer,
        scheduler,
        total_steps=experiment.max_steps,
        accum_steps=accum,
        clip_norm=experiment.clip_norm,
        max_bad_steps=experiment.max_bad_steps,
        log_every_n_steps=experiment.log_every_n_steps,
        seed=experiment.seed,
    )

    callbacks: list[L.Callback] = [
        RNGStateCallback(),
        # Periodic save for resuming; no top-k files, only last.ckpt.
        ModelCheckpoint(
            dirpath=checkpoint_dir,
            every_n_train_steps=experiment.checkpoint_every_n_steps,
            save_last=True,
            save_top_k=0,
        ),
        # SIGTERM (SLURM time limit, scancel), Ctrl-C and crashes. Lightning turns
        # SIGTERM into an exception after the current table.
        OnExceptionCheckpoint(dirpath=checkpoint_dir),
    ]
    if experiment.save_every > 0:
        callbacks.append(StepCheckpoint(checkpoint_dir, experiment.save_every))
    if evaluator is not None:
        callbacks += [
            EvaluatorCallback(evaluator, run_dir),
            ModelCheckpoint(
                dirpath=checkpoint_dir,
                filename="best",
                monitor="eval/log_loss",
                mode="min",
                save_top_k=1,
                save_on_train_epoch_end=True,
                enable_version_counter=False,  # overwrite best.ckpt, no best-v1
            ),
        ]

    loggers: list[Any] = [CSVLogger(run_dir, name="", version="")]
    if logger is not None:
        loggers.append(logger(save_dir=str(run_dir), name=experiment.name))

    # Runs with different group_size / accum_steps splits are comparable by this.
    hparams = {**(config or {}), "tables_per_update": tables_per_update}
    for run_logger in loggers:
        run_logger.log_hyperparams(hparams)

    # SLURM's SIGTERM handling is ours (OnExceptionCheckpoint); auto-requeue
    # would call scontrol, which is not available inside the container.
    plugins: list[Any] = (
        [SLURMEnvironment(auto_requeue=False)] if SLURMEnvironment.detect() else []
    )

    make_trainer = trainer or L.Trainer
    precision = getattr(trainer, "keywords", {}).get("precision", "auto")
    trainer_kwargs: dict[str, Any] = dict(
        precision=resolve_precision(precision),
        max_steps=experiment.max_steps,
        max_epochs=-1,
        # An epoch ends on an update boundary, once per evaluation interval.
        limit_train_batches=experiment.eval_every_n_steps * accum,
        accumulate_grad_batches=accum,
        log_every_n_steps=experiment.log_every_n_steps,
        callbacks=callbacks,
        logger=loggers,
        plugins=plugins,
        default_root_dir=str(run_dir),
        enable_checkpointing=True,
        num_sanity_val_steps=0,
    )
    fit_trainer = make_trainer(**trainer_kwargs)
    fit_trainer.fit(
        module, train_dataloaders=data, ckpt_path=resolve_resume(experiment.resume)
    )
    return fit_trainer
