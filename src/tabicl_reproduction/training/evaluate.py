"""Evaluation: load saved weights and score them on the benchmark.

evaluate() takes the same pieces as train() and knows nothing about Hydra;
configs/ builds its arguments and scripts/evaluate.py calls it:

    uv run python -m scripts.evaluate model=small checkpoint=<run dir>

The model config must be the one the run was trained with.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightning as L
import torch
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


def load_model(model: nn.Module, path: str | Path, weights: str = "best") -> int:
    """Load trained weights into model and return the step they were saved at.

    path is a run directory, a Lightning .ckpt file or a legacy .pt file.
    - Directory: checkpoints/<weights>.ckpt, else the legacy <weights>.pt.
      weights is "best" or "last"; the legacy name "model" means "last".
    - .ckpt: the averaged weights that schedule-free optimizers evaluate at
      (eval_state_dict) if present, else the model's state_dict.
    - .pt: {"model": state_dict, "step": step}, written by the old Trainer.
    Needs no Trainer, so it also works for inference.
    """
    path = Path(path)
    if path.is_dir():
        name = "last" if weights == "model" else weights
        ckpt = path / "checkpoints" / f"{name}.ckpt"
        path = ckpt if ckpt.exists() else path / f"{weights}.pt"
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
