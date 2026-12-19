import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from tabicl_reproduction.training.evaluator import Evaluator
from tabicl_reproduction.training.module import TabICLModule


class StepCheckpoint(ModelCheckpoint):
    """Keeps every checkpoint it saves (step_<N>.ckpt, N = optimizer steps).

    Its own state key: Lightning refuses two ModelCheckpoints with the same
    settings, and the periodic last.ckpt one often has the same interval.
    """

    def __init__(self, dirpath: str | Path, every_n_train_steps: int):
        super().__init__(
            dirpath=dirpath,
            filename="step_{step}",
            auto_insert_metric_name=False,
            every_n_train_steps=every_n_train_steps,
            save_top_k=-1,
            enable_version_counter=False,  # never write step_10-v1.ckpt
        )

    @property
    def state_key(self) -> str:
        return "StepCheckpoint"


class EvaluatorCallback(Callback):
    """Scores the model on real tables at the end of every epoch.

    One epoch is one evaluation interval (see train()). Logs eval/<metric>
    (the ModelCheckpoint that keeps best.ckpt monitors eval/log_loss) and
    appends the per-dataset scores to <run_dir>/eval_datasets.jsonl, which is
    uploaded to W&B at the end if a WandbLogger is attached.
    """

    def __init__(self, evaluator: Callable[..., Evaluator], run_dir: str | Path):
        self.evaluator_factory = evaluator
        self.path = Path(run_dir) / "eval_datasets.jsonl"
        self.run_dir = Path(run_dir)
        self.evaluator: Evaluator | None = None

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        # Built here, not in train(), because it needs the model's device.
        self.evaluator = self.evaluator_factory(pl_module.model, pl_module.device)

    def on_train_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        assert self.evaluator is not None and isinstance(pl_module, TabICLModule)
        with pl_module.inference():
            result = self.evaluator.evaluate()
        pl_module.log_dict(
            {f"eval/{k}": float(v) for k, v in result["summary"].items()},
            on_step=False,
            on_epoch=True,
            batch_size=1,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as file:
            for row in result["datasets"]:
                file.write(json.dumps({"step": trainer.global_step} | row) + "\n")

    def on_fit_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if not self.path.exists():
            return
        for logger in trainer.loggers:
            if isinstance(logger, WandbLogger):
                # W&B gets only the mean eval scores, so the per-dataset
                # scores go to the run's Files tab as a file.
                logger.experiment.save(
                    str(self.path), base_path=str(self.run_dir), policy="now"
                )


class RNGStateCallback(Callback):
    """Saves the random generators in the checkpoint and restores them on resume.

    Lightning does not save them. With them restored, a resumed run draws the
    same random numbers in this process as an uninterrupted one would, and the
    DataLoader workers get their seeds from the restored torch generator.
    """

    def state_dict(self) -> dict[str, Any]:
        np_state = np.random.get_state()
        return {
            "python": random.getstate(),
            # The keys array as a tensor, so the checkpoint loads with weights_only.
            "numpy": (np_state[0], torch.from_numpy(np_state[1]), *np_state[2:]),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        random.setstate(state_dict["python"])
        name, keys, *rest = state_dict["numpy"]
        np.random.set_state((name, keys.numpy(), *rest))
        torch.set_rng_state(state_dict["torch"].cpu())
        if state_dict["cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in state_dict["cuda"]])
