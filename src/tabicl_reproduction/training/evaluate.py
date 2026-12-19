"""Evaluation: load saved weights and score them on the benchmark.

evaluate() takes the same pieces as train() and knows nothing about Hydra;
configs/ builds its arguments and scripts/evaluate.py calls it:

    uv run python -m scripts.evaluate model=small checkpoint=<run dir>

The model config must be the one the run was trained with.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightning as L
import torch
from hydra_zen import load_from_yaml
from omegaconf import DictConfig
from torch import nn

from tabicl_reproduction.training.evaluator import Evaluator


def select_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_weights_path(path: str | Path, weights: str = "best") -> Path:
    """The weights file for a run directory (or the file itself).

    - .ckpt/.pt file: itself.
    - Directory: checkpoints/<weights>.ckpt, else the legacy <weights>.pt.
      weights is "best", "last" or "step_<N>"; the legacy name "model" means
      "last" for .ckpt files and model.pt for legacy runs.
    """
    path = Path(path)
    if not path.is_dir():
        return path
    name = "last" if weights == "model" else weights
    ckpt = path / "checkpoints" / f"{name}.ckpt"
    return ckpt if ckpt.exists() else path / f"{weights}.pt"


def saved_seed(path: str | Path, weights: str = "best") -> int | None:
    """The seed a checkpoint was trained with; None if it did not record one."""
    state = torch.load(
        resolve_weights_path(path, weights), map_location="cpu", weights_only=True
    )
    return state.get("seed")


def saved_step(path: str | Path, weights: str = "best") -> int:
    """The optimizer step a checkpoint was saved at, without building a model."""
    path = resolve_weights_path(path, weights)
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state["global_step"] if path.suffix == ".ckpt" else state["step"]


def load_model(model: nn.Module, path: str | Path, weights: str = "best") -> int:
    """Load trained weights into model and return the step they were saved at.

    path is a run directory, a Lightning .ckpt file or a legacy .pt file; see
    resolve_weights_path for how a directory is searched ("step_<N>" finds
    checkpoints/step_<N>.ckpt or the legacy step_<N>.pt).
    - .ckpt: the averaged weights that schedule-free optimizers evaluate at
      (eval_state_dict) if present, else the model's state_dict.
    - .pt: {"model": state_dict, "step": step}, written by the old Trainer.
    Needs no Trainer, so it also works for inference.
    """
    path = resolve_weights_path(path, weights)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if path.suffix != ".ckpt":
        model.load_state_dict(state["model"])
        return state["step"]
    if "eval_state_dict" in state:
        weights_state = state["eval_state_dict"]
    else:
        # The module keeps the model as an attribute, so Lightning prefixes its keys.
        weights_state = {
            key.removeprefix("model."): value
            for key, value in state["state_dict"].items()
        }
    model.load_state_dict(weights_state)
    return state["global_step"]


@dataclass
class RunInfo:
    """What a run's saved config says: config.model builds its model."""

    config: DictConfig
    seed: int | None
    total_steps: int


def run_info(run_dir: str | Path) -> RunInfo:
    """Config, seed and number of optimizer steps of a training run.

    Reads <run_dir>/.hydra/config.yaml in both layouts: the Lightning runs
    (experiment.seed, experiment.max_steps) and the runs trained before the
    Lightning refactor (cfg.seed, epochs * steps_per_epoch), so their weights
    can still be scored. config.model is the model config in both.
    """
    config = load_from_yaml(Path(run_dir) / ".hydra" / "config.yaml")
    assert isinstance(config, DictConfig)
    if "experiment" in config:
        return RunInfo(config, config.experiment.seed, config.experiment.max_steps)
    return RunInfo(config, config.cfg.seed, config.epochs * config.steps_per_epoch)


def evaluate(
    model: nn.Module,
    evaluator: Callable[..., Evaluator],
    checkpoint: str,
    weights: str = "best",
    device: str = "auto",
    seed: int = 0,
    run_dir: str = ".",
) -> dict[str, Any]:
    """Score saved weights on the benchmark and write <run_dir>/eval.json.

    checkpoint is a training run directory (uses the weights: "best" or
    "last"), a .ckpt file or a legacy .pt file. evaluator is a partial that
    gets (model, device).
    """
    L.seed_everything(seed)
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch_device = select_device(device)
    step = load_model(model, checkpoint, weights)
    model.to(torch_device)

    result = evaluator(model, torch_device).evaluate()
    (out_dir / "eval.json").write_text(
        json.dumps({"checkpoint": checkpoint, "step": step, **result}, indent=2)
    )
    print(f"Evaluated {checkpoint} (step {step}): {result['summary']}")
    print(f"Writing results to {out_dir}")
    return result
