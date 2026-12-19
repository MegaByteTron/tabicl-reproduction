import hashlib
import json
import math
import shutil
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from hydra_zen import load_from_yaml, save_as_yaml
from omegaconf import DictConfig, OmegaConf
from torch import nn

from .trainer import Trainer

# SLURM sends SIGUSR2 shortly before the time limit (submitit asks for it
# 90 s early) and SIGTERM when it kills the job; Ctrl-C sends SIGINT.
STOP_SIGNALS = (signal.SIGUSR2, signal.SIGTERM, signal.SIGINT)
CHECKPOINT_CONFIG = Path(".hydra/checkpoint_config.yaml")


@dataclass(frozen=True)
class CheckpointPlan:
    """Resolved training provenance shared by final and scheduled weights."""

    seed: int | None
    total_steps: int
    checkpoint_steps: tuple[int, ...]
    config_digest: str

    @classmethod
    def from_config(cls, config: DictConfig) -> "CheckpointPlan":
        total = config.epochs * config.steps_per_epoch
        steps = tuple(config.get("checkpoint_steps") or ())
        if any(type(step) is not int or not 1 <= step <= total for step in steps):
            raise ValueError(f"checkpoint_steps must be integers in 1..{total}")
        if len(set(steps)) != len(steps):
            raise ValueError("checkpoint_steps must be distinct")
        seed = config.cfg.seed
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError("seed must be an integer in 0..2**32-1")
        if steps and seed is None:
            raise ValueError("checkpoint_steps requires a recorded training seed")
        if steps and config.get("evaluator") is not None:
            raise ValueError("Scheduled fixed-step training requires evaluator=null")
        # Include the settings that affect the training trajectory. Output
        # paths, the resume path, log cadence and job metadata can change.
        resolved = OmegaConf.to_container(config, resolve=True)
        assert isinstance(resolved, dict)
        training = {
            key: resolved[key]
            for key in (
                "model",
                "data",
                "criterion",
                "optimizer",
                "scheduler",
                "epochs",
                "steps_per_epoch",
                "accum_steps",
                "clip_norm",
                "precision",
                "device",
                "evaluator",
            )
        }
        digest = hashlib.sha256(
            json.dumps(training, sort_keys=True).encode()
        ).hexdigest()
        return cls(seed, total, tuple(sorted(steps)), digest)


def save_checkpoint_config(
    config: DictConfig, directory: Path, plan: CheckpointPlan
) -> None:
    """Keep the original resolved config beside every compatible weights file."""
    path = directory / CHECKPOINT_CONFIG
    if path.exists():
        existing = load_from_yaml(path)
        if (
            not isinstance(existing, DictConfig)
            or CheckpointPlan.from_config(existing) != plan
        ):
            raise ValueError(f"{path} belongs to a different training plan")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    save_as_yaml(config, temp, resolve=True)
    temp.replace(path)
    # Keep the existing score command usable even with a custom output path.
    hydra_path = path.with_name("config.yaml")
    if not hydra_path.exists():
        save_as_yaml(config, hydra_path, resolve=True)


def _validate_fixed_step(
    path: Path, state: dict[str, Any], step: int, plan: CheckpointPlan | None
) -> None:
    selection = state.get("selection")
    if path.name in {"best.pt", "last.pt"} or selection not in {"final", "scheduled"}:
        raise ValueError(f"{path} is not a final or scheduled weights checkpoint")
    if plan is None or plan.seed is None or state.get("provenance") != asdict(plan):
        raise ValueError(
            f"{path} has missing or incompatible training provenance (configuration, seed or schedule)"
        )
    planned = (
        step == plan.total_steps
        if selection == "final"
        else step in plan.checkpoint_steps
    )
    if not planned:
        raise ValueError(f"Step {step} was not predetermined for {path}")
    saved_step, updates = state.get("step"), state.get("optimizer_updates")
    if (
        type(saved_step) is not int
        or type(updates) is not int
        or saved_step != step
        or updates != step
    ):
        raise ValueError(
            f"{path} has step {saved_step} and {updates} optimizer updates, expected {step}"
        )


def load_model(
    model: nn.Module,
    path: str | Path,
    weights: str = "best",
    *,
    fixed_step: int | None = None,
    plan: CheckpointPlan | None = None,
) -> int:
    """Load trained weights into model and return the step they were saved at.

    path is a weights file (best.pt, model.pt) or a run directory, in which
    case <weights>.pt is used. Needs no Trainer, so it also works for inference.
    fixed_step requires final or scheduled weights with verified provenance.
    """
    path = Path(path)
    if path.is_dir():
        path = path / f"{weights}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if fixed_step is not None:
        _validate_fixed_step(path, state, fixed_step, plan)
    model.load_state_dict(state["model"], strict=True)
    return state["step"]


def _atomic_save(obj: Any, path: Path) -> None:
    # Write to a temporary file and rename, so a job that gets killed
    # mid-write never leaves a broken checkpoint.
    tmp_path = path.with_suffix(".tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(path)


class Checkpointer:
    """Saves everything needed to resume a run, plus the best and final weights.

    Files in directory:
    - last.pt: full trainer state (resume from it with resume=<run dir>)
    - best.pt: model weights with the best value of the monitored metric
    - model.pt: model weights at the end of training
    - step_<N>.pt: model weights at a predetermined optimizer update
    """

    def __init__(
        self,
        directory: str | Path,
        every_min: float = 20.0,
        monitor: str = "eval/log_loss",
        mode: str = "min",
        plan: CheckpointPlan | None = None,
    ):
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.every_s = every_min * 60
        self.monitor = monitor
        self.mode = mode
        self.plan = plan
        self.best: float | None = None
        self._last_save = time.monotonic()

    @property
    def last_path(self) -> Path:
        return self.directory / "last.pt"

    @property
    def scheduled(self) -> bool:
        return self.plan is not None and bool(self.plan.checkpoint_steps)

    def save(self, trainer: Trainer) -> None:
        _atomic_save(
            {
                "trainer": trainer.state_dict(),
                "best": self.best,
                "provenance": asdict(self.plan) if self.plan is not None else None,
            },
            self.last_path,
        )
        self._last_save = time.monotonic()

    def maybe_save(self, trainer: Trainer) -> bool:
        """Export scheduled weights and save last.pt on the wall-clock cadence."""
        updates = trainer.optimizer_updates
        if self.plan is not None and self.plan.checkpoint_steps:
            if updates != trainer.step:
                raise RuntimeError(
                    f"Fixed-step training skipped optimizer update {trainer.step}; "
                    f"completed {updates} updates"
                )
            if updates in self.plan.checkpoint_steps:
                self._save_weights(trainer, f"step_{updates}.pt", "scheduled")
        if time.monotonic() - self._last_save < self.every_s:
            return False
        self.save(trainer)
        return True

    def _improved(self, value: float) -> bool:
        if self.best is None:
            return True
        return value < self.best if self.mode == "min" else value > self.best

    def _save_weights(
        self, trainer: Trainer, name: str, selection: str, **extra: Any
    ) -> None:
        # Schedule-free optimizers keep the weights to evaluate apart from the
        # training weights; inference() swaps them in.
        with trainer.inference(preserve_weights=True):
            metadata = {
                "optimizer_updates": trainer.optimizer_updates,
                "selection": selection,
            }
            if self.plan is not None:
                metadata["provenance"] = asdict(self.plan)
            state = {"model": trainer.model.state_dict(), "step": trainer.step}
            _atomic_save(extra | metadata | state, self.directory / name)

    def update_best(self, trainer: Trainer, metrics: dict[str, float]) -> bool:
        """Save best.pt if metrics[monitor] is the best value so far."""
        value = metrics.get(self.monitor)
        if (
            self.scheduled
            or value is None
            or math.isnan(value)
            or not self._improved(value)
        ):
            return False
        self.best = value
        self._save_weights(trainer, "best.pt", "metric", **{self.monitor: value})
        return True

    def _scheduled_files(self, directory: Path, through_step: int) -> list[Path]:
        if self.plan is None:
            return []
        paths = []
        for step in self.plan.checkpoint_steps:
            if step > through_step:
                break
            path = directory / f"step_{step}.pt"
            if not path.is_file():
                raise RuntimeError(f"Missing scheduled checkpoint: {path}")
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            _validate_fixed_step(path, state, step, self.plan)
            if state["selection"] != "scheduled" or not isinstance(
                state.get("model"), dict
            ):
                raise ValueError(f"{path} does not contain scheduled weights")
            paths.append(path)
        return paths

    def save_model(self, trainer: Trainer, *, completed: bool = True) -> None:
        if self.plan is not None and self.plan.checkpoint_steps:
            if not completed:
                return
            target = self.plan.total_steps
            if trainer.step != target or trainer.optimizer_updates != target:
                raise RuntimeError(
                    f"Fixed-step training completed {trainer.optimizer_updates} "
                    f"optimizer updates, expected {target}"
                )
            self._scheduled_files(self.directory, target)
        self._save_weights(trainer, "model.pt", "final")

    def load(self, trainer: Trainer, path: str | Path) -> None:
        """Restore a run from last.pt, or from a run directory containing it."""
        path = Path(path)
        if path.is_dir():
            path = path / "last.pt"
        # Load to CPU: the RNG states must be CPU tensors; load_state_dict
        # copies the weights onto the trainer's device.
        state = torch.load(path, map_location="cpu", weights_only=True)
        if self.plan is not None and state.get("provenance") != asdict(self.plan):
            if self.plan.checkpoint_steps:
                raise ValueError(
                    "Resuming scheduled checkpoints requires the original training plan and seed"
                )
            self.plan = None
        trainer.load_state_dict(state["trainer"])
        if self.scheduled:
            if trainer.optimizer_updates != trainer.step:
                raise ValueError(
                    "Cannot resume a fixed-step run with skipped optimizer updates"
                )
            for snapshot in self._scheduled_files(path.parent, trainer.step):
                destination = self.directory / snapshot.name
                if snapshot.resolve() != destination.resolve():
                    # Preserve earlier curve points when Hydra creates a new run directory.
                    temp = destination.with_suffix(".tmp")
                    shutil.copyfile(snapshot, temp)
                    temp.replace(destination)
        self.best = state["best"]

    def install_signal_handlers(self, trainer: Trainer) -> None:
        """Ask the trainer to stop (and save) when SLURM or Ctrl-C ends the run."""

        def request_stop(signum: int, frame: Any) -> None:
            print(f"Received {signal.Signals(signum).name}, stopping after this step.")
            trainer.stop_requested = True
            trainer.stop_reason = signal.Signals(signum).name

        for sig in STOP_SIGNALS:
            signal.signal(sig, request_stop)
