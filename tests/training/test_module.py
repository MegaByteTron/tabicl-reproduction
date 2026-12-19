import copy
import math
from functools import partial

import lightning as L
import pandas as pd
import pytest
import schedulefree
import torch
from lightning.pytorch.loggers import CSVLogger

from tabicl_reproduction.data import TableSample
from tabicl_reproduction.training.module import TabICLModule
from tabicl_reproduction.training.optim import constant_schedule, muon_adamw

from .conftest import tiny_model


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


ADAMW = partial(torch.optim.AdamW, lr=1e-3)


def make_module(optimizer=ADAMW, **kwargs) -> TabICLModule:
    kwargs.setdefault("accum_steps", 1)
    return TabICLModule(
        tiny_model(), optimizer, constant_schedule, total_steps=10, **kwargs
    )


def fit(module, loader, accum_steps=1, **kwargs) -> L.Trainer:
    """Run Lightning on the CPU until the loader is exhausted."""
    kwargs.setdefault("logger", False)
    kwargs.setdefault("enable_checkpointing", False)
    trainer = L.Trainer(
        accelerator="cpu",
        accumulate_grad_batches=accum_steps,
        max_epochs=1,
        enable_progress_bar=False,
        enable_model_summary=False,
        **kwargs,
    )
    trainer.fit(module, loader)
    return trainer


def param_copy(module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.model.parameters()]


def same(a, b) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_update_every_accum_steps(table_loader):
    module = make_module(accum_steps=3)
    before = param_copy(module)

    trainer = fit(module, table_loader(), accum_steps=3, max_steps=2)
    # Three tables per update.
    assert trainer.global_step == 2 and module.tables_seen == 6
    assert not same(before, module.model.parameters())


def test_accumulation_averages_gradients(make_sample, table_loader):
    samples = [make_sample(), make_sample(n_features=2)]
    grads = []

    class Capture(TabICLModule):
        def optimizer_step(self, *args, **kwargs):
            super().optimizer_step(*args, **kwargs)
            grads.extend(
                p.grad.clone() for p in self.model.parameters() if p.grad is not None
            )

    module = Capture(
        tiny_model(), ADAMW, constant_schedule, total_steps=10, accum_steps=2,
        clip_norm=None,
    )  # fmt: skip
    reference = copy.deepcopy(module.model)

    per_table = []
    for sample in samples:
        reference.zero_grad()
        X_train, y_train, X_test, _ = (t.unsqueeze(0) for t in sample)
        logits = reference(torch.cat([X_train, X_test], dim=1), y_train)[0]
        module.criterion(logits, sample.y_test).backward()
        per_table.append(
            [p.grad.clone() for p in reference.parameters() if p.grad is not None]
        )

    loader = torch.utils.data.DataLoader(ListDataset(samples), batch_size=None)
    fit(module, loader, accum_steps=2)
    for grad, *expected in zip(grads, *per_table, strict=True):
        torch.testing.assert_close(grad, sum(expected) / 2, rtol=1e-4, atol=1e-6)


def test_clipping_limits_the_norm_and_logs_the_raw_one(table_loader, tmp_path):
    grads = []

    class Capture(TabICLModule):
        def optimizer_step(self, *args, **kwargs):
            super().optimizer_step(*args, **kwargs)
            grads.extend(p.grad for p in self.model.parameters() if p.grad is not None)

    module = Capture(
        tiny_model(), ADAMW, constant_schedule, total_steps=10, clip_norm=1e-3,
        log_every_n_steps=1,
    )  # fmt: skip
    logger = CSVLogger(tmp_path)
    fit(module, table_loader(1), logger=logger, log_every_n_steps=1)

    clipped = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads]))
    assert clipped == pytest.approx(1e-3, rel=1e-3)
    logged = pd.read_csv(logger.log_dir + "/metrics.csv")
    assert logged["train/grad_norm"].dropna().iloc[0] > 1e-3


def test_every_logger_gets_the_same_window(table_loader, tmp_path):
    # W&B and the CSV file are both attached in train(); the second logger once
    # got an empty window (NaN loss) because each call started a new one.
    first, second = CSVLogger(tmp_path / "a"), CSVLogger(tmp_path / "b")
    module = make_module(log_every_n_steps=2)
    fit(module, table_loader(4), logger=[first, second], log_every_n_steps=2)

    rows = [pd.read_csv(f"{lg.log_dir}/metrics.csv") for lg in (first, second)]
    a, b = (r.dropna(subset=["train/loss"]) for r in rows)
    assert len(a) == len(b) > 0
    assert a["train/loss"].tolist() == b["train/loss"].tolist()


def test_table_without_known_test_labels_is_skipped(make_sample):
    sample = make_sample()
    sample.y_test[:] = -1
    module = make_module()
    before = param_copy(module)

    trainer = fit(
        module, torch.utils.data.DataLoader(ListDataset([sample]), batch_size=None)
    )
    assert module.tables_seen == 1
    # As before: the update happens with no gradient and is not a bad step.
    assert trainer.global_step == 1 and module.skipped_steps == 0
    assert same(before, module.model.parameters())


def test_nonfinite_gradient_skips_the_update(table_loader):
    module = make_module()
    param = next(module.model.parameters())
    param.register_hook(lambda grad: torch.full_like(grad, math.inf))
    before = param.detach().clone()

    trainer = fit(module, table_loader(1))
    assert module.skipped_steps == 1 and trainer.global_step == 1
    torch.testing.assert_close(param, before)  # weights untouched


def test_broken_weights_stop_training(table_loader):
    module = make_module(max_bad_steps=2)
    with torch.no_grad():
        next(module.model.parameters()).fill_(math.nan)  # every loss is NaN now

    trainer = L.Trainer(
        accelerator="cpu", max_steps=1, enable_progress_bar=False, logger=False,
        enable_checkpointing=False,
    )  # fmt: skip
    trainer.fit(make_module(max_bad_steps=2), table_loader(1))  # one bad step: fine

    with pytest.raises(RuntimeError, match="non-finite"):
        fit(module, table_loader(2))
    assert module.skipped_steps == 2


def test_inference_switches_schedule_free_weights(table_loader):
    module = make_module(partial(schedulefree.AdamWScheduleFree, lr=1e-2))
    trainer = fit(module, table_loader(3))

    train_weights = param_copy(module)
    with module.inference():
        assert not module.model.training
        eval_weights = param_copy(module)
    assert module.model.training
    assert not same(train_weights, eval_weights)
    for a, b in zip(train_weights, module.model.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    assert trainer.global_step == 3


def test_window_metric_keys(table_loader, tmp_path):
    module = make_module(log_every_n_steps=2)
    logger = CSVLogger(tmp_path)
    fit(module, table_loader(5), logger=logger, log_every_n_steps=2)

    metrics = pd.read_csv(logger.log_dir + "/metrics.csv")
    logged = metrics.dropna(subset=["train/loss"])
    assert logged["step"].tolist() == [2, 4]
    for key in ["train/loss", "train/accuracy", "train/lr", "train/grad_norm"]:
        assert key in logged
    for key in ["train/skipped_steps", "train/nonfinite_losses", "prior/n_features"]:
        assert key in logged
    for key in ["prior/n_rows", "prior/n_classes", "time/data", "time/compute"]:
        assert key in logged
    for key in ["time/train_total", "speed/tables_per_sec", "progress/tables_seen"]:
        assert key in logged
    assert logged["progress/tables_seen"].tolist() == [2, 4]
    assert logged["prior/n_rows"].iloc[0] == 32  # 24 train + 8 test rows
    assert logged["prior/n_classes"].iloc[0] == 3
    # The epoch summary is logged when the loader ends.
    assert {"epoch/loss", "epoch/accuracy", "progress/epoch"} <= set(metrics.columns)


def test_logged_lr_includes_schedule_free_warmup(table_loader, tmp_path):
    optimizer = partial(schedulefree.AdamWScheduleFree, lr=1e-2, warmup_steps=100)
    module = make_module(optimizer, log_every_n_steps=1)
    logger = CSVLogger(tmp_path)
    fit(module, table_loader(2), logger=logger, log_every_n_steps=1)

    metrics = pd.read_csv(logger.log_dir + "/metrics.csv")
    # Early in the warm-up the real lr is far below the configured 1e-2.
    assert metrics["train/lr"].dropna().iloc[0] < 1e-3


def test_checkpoint_has_counters_and_averaged_weights(table_loader, tmp_path):
    module = make_module(partial(schedulefree.AdamWScheduleFree, lr=1e-2))
    trainer = fit(module, table_loader(3))
    trainer.save_checkpoint(tmp_path / "a.ckpt")

    state = torch.load(tmp_path / "a.ckpt", weights_only=True)
    assert state["tabicl_state"]["tables_seen"] == 3
    assert state["global_step"] == 3
    with module.inference():
        averaged = module.model.state_dict()["x_embed.weight"].clone()
    train_weights = state["state_dict"]["model.x_embed.weight"]
    assert not torch.equal(train_weights, state["eval_state_dict"]["x_embed.weight"])
    torch.testing.assert_close(averaged, state["eval_state_dict"]["x_embed.weight"])

    plain = make_module()
    fit(plain, table_loader(1)).save_checkpoint(tmp_path / "b.ckpt")
    assert "eval_state_dict" not in torch.load(tmp_path / "b.ckpt", weights_only=True)


def test_muon_optimizer_steps_and_resumes(table_loader, tmp_path):
    module = make_module(partial(muon_adamw, lr=1e-3))
    before = param_copy(module)
    trainer = fit(module, table_loader(2))
    assert trainer.global_step == 2
    assert not same(before, module.model.parameters())
    trainer.save_checkpoint(tmp_path / "muon.ckpt")

    resumed = make_module(partial(muon_adamw, lr=1e-3))
    trainer = L.Trainer(
        accelerator="cpu", max_steps=4, enable_progress_bar=False, logger=False,
        enable_checkpointing=False, enable_model_summary=False,
    )  # fmt: skip
    trainer.fit(resumed, table_loader(), ckpt_path=str(tmp_path / "muon.ckpt"))
    assert trainer.global_step == 4 and resumed.tables_seen == 4


def test_inference_restores_schedule_free_weights_exactly(table_loader):
    module = make_module(partial(schedulefree.AdamWScheduleFree, lr=1e-2))
    fit(module, table_loader(3))

    before = [p.detach().clone() for p in module.model.parameters()]
    for _ in range(3):  # rounding errors would pile up over repeated switches
        with module.inference():
            pass
    for a, b in zip(before, module.model.parameters(), strict=True):
        assert torch.equal(a, b)


def grads_of_one_update(module, loader, accum_steps) -> list[torch.Tensor]:
    grads = []

    class Capture(type(module)):
        def optimizer_step(self, *args, **kwargs):
            super().optimizer_step(*args, **kwargs)
            grads.extend(p.grad.clone() for p in self.model.parameters())

    module.__class__ = Capture
    fit(module, loader, accum_steps=accum_steps, max_steps=1)
    return grads


def test_group_gradient_equals_accumulating_its_tables(make_group):
    # Token-mean over the group equals the mean of per-table means only if
    # every table has the same number of labelled test rows, so make_group has
    # no -1 labels. fp32, so the two paths agree to rounding.
    group = make_group()
    tables = [TableSample(*(t[i] for t in group)) for i in range(4)]

    grouped = make_module(clip_norm=None)
    single = make_module(clip_norm=None)
    single.model.load_state_dict(grouped.model.state_dict())

    grouped_loader = torch.utils.data.DataLoader(ListDataset([group]), batch_size=None)
    single_loader = torch.utils.data.DataLoader(ListDataset(tables), batch_size=None)
    expected = grads_of_one_update(single, single_loader, accum_steps=4)
    got = grads_of_one_update(grouped, grouped_loader, accum_steps=1)

    for a, b in zip(got, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
    assert grouped.tables_seen == single.tables_seen == 4


def test_tables_seen_counts_tables_not_batches(make_group):
    loader = torch.utils.data.DataLoader(
        ListDataset([make_group(), make_group()]), batch_size=None
    )
    module = make_module()
    trainer = fit(module, loader, accum_steps=2)
    assert module.tables_seen == 8 and trainer.global_step == 1


def test_group_prior_stats_are_per_table(make_group, tmp_path):
    group = make_group((2, 3, 4, 3), n_train=10, n_test=6, n_features=5)
    loader = torch.utils.data.DataLoader(ListDataset([group]), batch_size=None)
    logger = CSVLogger(tmp_path)
    fit(make_module(log_every_n_steps=1), loader, logger=logger, log_every_n_steps=1)

    logged = pd.read_csv(logger.log_dir + "/metrics.csv").dropna(subset=["train/loss"])
    assert logged["prior/n_classes"].iloc[0] == 3  # (2 + 3 + 4 + 3) / 4
    assert logged["prior/n_rows"].iloc[0] == 16
    assert logged["prior/n_features"].iloc[0] == 5
    assert logged["progress/tables_seen"].iloc[0] == 4


def test_group_without_labelled_test_rows_is_skipped(make_group):
    group = make_group()
    group.y_test[:] = -1
    module = make_module()
    before = param_copy(module)
    loader = torch.utils.data.DataLoader(ListDataset([group]), batch_size=None)

    trainer = fit(module, loader)
    assert module.tables_seen == 4 and module.skipped_steps == 0
    assert trainer.global_step == 1 and same(before, module.model.parameters())


def test_nonfinite_group_is_skipped_and_counted(make_group, tmp_path):
    module = make_module(log_every_n_steps=1)
    with torch.no_grad():
        next(module.model.parameters()).fill_(math.nan)  # every loss is NaN now
    loader = torch.utils.data.DataLoader(ListDataset([make_group()]), batch_size=None)
    logger = CSVLogger(tmp_path)
    fit(module, loader, logger=logger, log_every_n_steps=1)

    assert module.skipped_steps == 1 and module.tables_seen == 4
    logged = pd.read_csv(logger.log_dir + "/metrics.csv")
    assert logged["train/nonfinite_losses"].dropna().iloc[0] == 1  # one group


def test_accuracy_counts_labelled_rows_of_the_group(make_group, tmp_path):
    group = make_group()
    group.y_test[0, :4] = -1  # unseen classes never count as correct
    loader = torch.utils.data.DataLoader(ListDataset([group]), batch_size=None)
    logger = CSVLogger(tmp_path)
    module = make_module(log_every_n_steps=1)
    model = module.model.eval()
    logits = model(torch.cat([group.X_train, group.X_test], dim=1), group.y_train)
    valid = group.y_test >= 0
    expected = (logits.argmax(-1)[valid] == group.y_test[valid]).float().mean()
    module.model.train()
    # The first logged step used these same weights: the update comes after.
    fit(module, loader, logger=logger, log_every_n_steps=1)
    logged = pd.read_csv(logger.log_dir + "/metrics.csv").dropna(subset=["train/loss"])
    assert logged["train/accuracy"].iloc[0] == pytest.approx(expected.item())
