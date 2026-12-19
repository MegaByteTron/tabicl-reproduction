import contextlib
import math
import time
from collections import defaultdict
from collections.abc import Callable, Generator, Iterable
from typing import Any

import lightning as L
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from tabicl_reproduction.data import TableSample


class TabICLModule(L.LightningModule):
    """Trains a TabICL model on a stream of tables.

    Tables differ in their number of features, so only tables of the same
    shape can be stacked: one Lightning batch is one table or one group of
    same-shape tables (use a DataLoader with batch_size=None, and
    PriorDataset.group_size for groups). One group is one forward pass.
    Trainer(accumulate_grad_batches=accum_steps) averages the gradients of
    accum_steps batches into one optimizer update ("step"), so an update sees
    group_size * accum_steps tables.

    Lightning's automatic optimization does the loop. We only override
    optimizer_step, to skip updates whose gradient is not finite.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Callable[[Iterable[nn.Parameter]], Optimizer],
        scheduler: Callable[..., LRScheduler],
        total_steps: int,
        accum_steps: int = 1,
        clip_norm: float | None = 1.0,
        max_bad_steps: int = 10,
        log_every_n_steps: int = 10,
        criterion: nn.Module | None = None,
        seed: int | None = None,
    ):
        super().__init__()
        self.model = model
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler
        self.total_steps = total_steps
        self.accum_steps = accum_steps
        self.clip_norm = clip_norm
        self.max_bad_steps = max_bad_steps
        self.log_every_n_steps = log_every_n_steps
        self.seed = seed  # stored in every checkpoint; a resume must keep it
        # A test class that never occurs in training has label -1.
        self.criterion = criterion or nn.CrossEntropyLoss(ignore_index=-1)

        self.tables_seen = 0
        self.skipped_steps = 0  # updates dropped because of a non-finite gradient
        self.train_time = 0.0  # seconds spent training, summed over resumed jobs

        self._nonfinite_in_step = 0  # batches of the current update with a NaN/inf loss
        self._bad_in_a_row = 0
        self._stepped = False  # an optimizer_step happened in the current batch
        self._window: defaultdict[str, float] = defaultdict(float)
        self._window_start = time.perf_counter()
        self._epoch: defaultdict[str, float] = defaultdict(float)
        self._batch_start = 0.0
        self._last_batch_end = time.perf_counter()

    # ----- modes -----

    def _set_optimizer_mode(self, train: bool) -> None:
        # Schedule-free optimizers evaluate at averaged weights and need to
        # be told which mode they are in; other optimizers have no such method.
        optimizer = self.trainer.optimizers[0] if self._trainer is not None else None
        method = getattr(optimizer, "train" if train else "eval", None)
        if callable(method):
            method()

    @contextlib.contextmanager
    def inference(self) -> Generator[None]:
        """Model and optimizer in evaluation mode (the weights to evaluate and ship)."""
        was_training = self.model.training
        # Switching a schedule-free optimizer to eval and back moves the
        # weights with rounding errors, so keep an exact copy to put back.
        optimizer = self.trainer.optimizers[0] if self._trainer is not None else None
        weights = (
            [(p, p.detach().clone()) for p in self.model.parameters()]
            if was_training and callable(getattr(optimizer, "eval", None))
            else []
        )
        self.model.eval()
        self._set_optimizer_mode(train=False)
        try:
            yield
        finally:
            if was_training:
                self.model.train()
                self._set_optimizer_mode(train=True)
                with torch.no_grad():
                    for parameter, saved in weights:
                        parameter.copy_(saved)

    def on_train_start(self) -> None:
        self._set_optimizer_mode(train=True)

    def on_train_epoch_start(self) -> None:
        self._set_optimizer_mode(train=True)
        self._epoch.clear()
        # The evaluation at the end of the last epoch is not data waiting time.
        self._last_batch_end = time.perf_counter()

    # ----- training -----

    def configure_optimizers(self) -> Any:
        optimizer = self.optimizer_factory(self.model.parameters())
        scheduler = self.scheduler_factory(optimizer, total_steps=self.total_steps)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def _record(self, **values: float) -> None:
        for name, value in values.items():
            self._window[name] += value

    def transfer_batch_to_device(
        self, batch: TableSample, device: torch.device, dataloader_idx: int
    ) -> TableSample:
        # Lightning cannot copy a frozen dataclass to the device on its own.
        return TableSample(*(t.to(device) for t in batch), dataset_id=batch.dataset_id)

    def training_step(self, batch: TableSample, batch_idx: int) -> torch.Tensor | None:
        # A batch is one table [n, F] or a group of same-shape tables
        # [G, n, F]; a table is a group of one.
        X_train, y_train, X_test, y_test = batch
        if X_train.ndim == 2:
            X_train, y_train, X_test, y_test = (
                t.unsqueeze(0) for t in (X_train, y_train, X_test, y_test)
            )
        X_train_test = torch.cat([X_train, X_test], dim=1)
        n_tables = X_train.shape[0]

        self.tables_seen += n_tables
        self._record(
            tables=n_tables,
            n_features=n_tables * X_train_test.shape[-1],
            n_rows=n_tables * X_train_test.shape[-2],
            n_classes=int((y_train.amax(dim=1) + 1).sum()),
        )

        valid = y_test >= 0
        if not valid.any():
            return None  # nothing to learn from; Lightning skips the backward pass

        logits = self.model(X_train_test, y_train)  # [G, n_test, n_classes]
        # One mean over all labelled test rows of the group (as in TabICLv2).
        # It equals the mean of the per-table losses only when every table has
        # the same number of labelled rows.
        loss = self.criterion(
            logits.reshape(-1, logits.shape[-1]).float(), y_test.reshape(-1)
        )
        if not torch.isfinite(loss):
            self._nonfinite_in_step += 1
            self._record(nonfinite_losses=1)
            return None

        accuracy = (logits.argmax(dim=-1)[valid] == y_test[valid]).float().mean()
        self._record(loss=loss.item(), accuracy=accuracy.item(), losses=1)
        self._epoch["loss"] += loss.item()
        self._epoch["accuracy"] += accuracy.item()
        self._epoch["losses"] += 1
        return loss

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        # Lightning's own path (optimizer.step(closure)) would clip before we
        # can look at the norm, so we run the closure (the last batch's
        # training_step and backward) ourselves and clip here: clip_grad_norm_
        # returns the pre-clip norm that we need for the finiteness check and
        # the log. This is why the Trainer gets no gradient_clip_val.
        if optimizer_closure is not None:
            optimizer_closure()
        max_norm = self.clip_norm if self.clip_norm is not None else math.inf
        grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)

        # Bad step: the gradient blew up, or every batch had a NaN/inf loss
        # (then there is no gradient at all, e.g. because the weights broke).
        # A step whose batches merely had no labels is not bad: it updates
        # with zero gradients, as before. Skipped steps still count as steps
        # for Lightning (global_step, scheduler), as before.
        all_losses_bad = self._nonfinite_in_step == self.accum_steps
        if torch.isfinite(grad_norm) and not all_losses_bad:
            optimizer.step()  # no closure: it already ran
            self._bad_in_a_row = 0
            self._record(grad_norm=grad_norm.item(), updates=1)
        else:
            optimizer.zero_grad(set_to_none=True)
            self.skipped_steps += 1
            self._bad_in_a_row += 1
            if self._bad_in_a_row >= self.max_bad_steps:
                raise RuntimeError(
                    f"{self._bad_in_a_row} optimizer steps in a row had a "
                    "non-finite loss or gradient; stopping (lower the learning rate?)"
                )
        self._nonfinite_in_step = 0
        self._stepped = True

    # ----- logging -----

    def on_train_batch_start(self, batch: TableSample, batch_idx: int) -> None:
        self._batch_start = time.perf_counter()
        self._record(data_time=self._batch_start - self._last_batch_end)

    def on_train_batch_end(self, outputs, batch: TableSample, batch_idx: int) -> None:
        now = time.perf_counter()
        self._record(compute_time=now - self._batch_start)
        self.train_time += now - self._last_batch_end
        self._last_batch_end = now

        if self._stepped:
            self._stepped = False
            if self.trainer.global_step % self.log_every_n_steps == 0:
                # Straight to the loggers: self.log would label the row with the
                # step before this one, because Lightning counts it afterwards.
                # Computed once: window_metrics() starts a new window.
                metrics = self.window_metrics()
                for logger in self.loggers:
                    logger.log_metrics(metrics, step=self.trainer.global_step)

    def window_metrics(self) -> dict[str, float]:
        """Averages since the last call, then starts a new window."""
        w, self._window = self._window, defaultdict(float)
        elapsed = time.perf_counter() - self._window_start
        self._window_start = time.perf_counter()

        tables = max(w["tables"], 1)
        group = self.trainer.optimizers[0].param_groups[0]
        metrics = {
            "train/loss": w["loss"] / w["losses"] if w["losses"] else math.nan,
            "train/accuracy": w["accuracy"] / w["losses"] if w["losses"] else math.nan,
            # Schedule-free keeps the warmed-up lr in "scheduled_lr".
            "train/lr": group.get("scheduled_lr", group["lr"]),
            "train/grad_norm": w["grad_norm"] / max(w["updates"], 1),
            "train/skipped_steps": self.skipped_steps,
            "train/nonfinite_losses": w["nonfinite_losses"],
            "prior/n_features": w["n_features"] / tables,
            "prior/n_rows": w["n_rows"] / tables,
            "prior/n_classes": w["n_classes"] / tables,
            "time/data": w["data_time"],
            "time/compute": w["compute_time"],
            "time/train_total": self.train_time,
            "speed/tables_per_sec": w["tables"] / elapsed if elapsed else math.nan,
            "progress/tables_seen": self.tables_seen,
            "progress/epoch": self.trainer.current_epoch,
        }
        if self.device.type == "cuda":
            metrics["gpu/mem_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.reset_peak_memory_stats()
        return metrics

    def on_train_epoch_end(self) -> None:
        # Lightning calls the callbacks (evaluator) before this hook, and the
        # monitoring ModelCheckpoint after it, so all epoch values are logged
        # before the best checkpoint is decided.
        n = max(self._epoch["losses"], 1)
        self.log_dict(
            {
                "progress/epoch": self.trainer.current_epoch + 1,
                "epoch/loss": self._epoch["loss"] / n,
                "epoch/accuracy": self._epoch["accuracy"] / n,
            },
            on_step=False,
            on_epoch=True,
            batch_size=1,
        )

    # ----- checkpoints -----

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["seed"] = self.seed
        checkpoint["tabicl_state"] = {
            "tables_seen": self.tables_seen,
            "skipped_steps": self.skipped_steps,
            "train_time": self.train_time,
            "bad_in_a_row": self._bad_in_a_row,
        }
        # No optimizer yet if the run fails while loading its resume checkpoint.
        optimizers = self.trainer.optimizers
        if optimizers and callable(getattr(optimizers[0], "eval", None)):
            # Schedule-free optimizers keep the weights to evaluate apart from
            # the training weights; load_model prefers these averaged weights.
            # Switching modes rewrites the parameters in place, so first copy
            # the training weights that Lightning put in the checkpoint.
            checkpoint["state_dict"] = {
                name: value.clone() for name, value in checkpoint["state_dict"].items()
            }
            with self.inference():
                checkpoint["eval_state_dict"] = {
                    name: value.detach().cpu().clone()
                    for name, value in self.model.state_dict().items()
                }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        # Checkpoints from before the seed was saved have none.
        saved_seed = checkpoint.get("seed")
        if saved_seed is not None and saved_seed != self.seed:
            raise ValueError(
                f"checkpoint was trained with seed {saved_seed}, not {self.seed}"
            )
        state = checkpoint["tabicl_state"]
        self.tables_seen = state["tables_seen"]
        self.skipped_steps = state["skipped_steps"]
        self.train_time = state["train_time"]
        self._bad_in_a_row = state["bad_in_a_row"]
