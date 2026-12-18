import os
import signal

import pytest
import torch

from tabicl_reproduction.training import Checkpointer, load_model

from .conftest import tiny_model


def test_resume_continues_the_run(make_trainer, tables, tmp_path):
    trainer = make_trainer()
    checkpointer = Checkpointer(tmp_path)
    trainer.fit(tables(), n_epochs=1, steps_per_epoch=2, checkpointer=checkpointer)

    resumed = make_trainer()
    Checkpointer(tmp_path / "next").load(resumed, tmp_path)  # a run dir works
    assert (resumed.step, resumed.epoch) == (2, 1)

    resumed.fit(tables(), n_epochs=2, steps_per_epoch=2)
    assert (resumed.step, resumed.epoch) == (4, 2)


def test_fit_writes_last_and_model(make_trainer, tables, tmp_path):
    make_trainer().fit(
        tables(), n_epochs=1, steps_per_epoch=1, checkpointer=Checkpointer(tmp_path)
    )
    assert (tmp_path / "last.pt").exists()
    state = torch.load(tmp_path / "model.pt", weights_only=True)
    assert set(state) == {
        "model",
        "step",
        "optimizer_updates",
        "selection",
        "target_aware_embedding",
    }
    assert state["selection"] == "final"
    assert state["step"] == state["optimizer_updates"] == 1


def test_best_follows_the_monitored_metric(make_trainer, tmp_path):
    trainer = make_trainer()
    checkpointer = Checkpointer(tmp_path, monitor="eval/log_loss", mode="min")

    assert checkpointer.update_best(trainer, {"eval/log_loss": 0.5})
    assert not checkpointer.update_best(trainer, {"eval/log_loss": 0.7})
    assert not checkpointer.update_best(trainer, {"other": 0.1})
    assert checkpointer.update_best(trainer, {"eval/log_loss": 0.4})

    best = torch.load(tmp_path / "best.pt", weights_only=True)
    assert best["eval/log_loss"] == 0.4
    assert best["selection"] == "metric"


def test_target_variant_mismatch_is_rejected_by_both_loaders(make_trainer, tmp_path):
    trainer = make_trainer()
    checkpointer = Checkpointer(tmp_path)
    checkpointer.save(trainer)
    checkpointer.save_model(trainer)
    for filename in ("last.pt", "model.pt"):
        path = tmp_path / filename
        state = torch.load(path, weights_only=True)
        torch.save(state | {"target_aware_embedding": False}, path)
    with pytest.raises(ValueError, match="target_aware_embedding"):
        checkpointer.load(trainer, tmp_path)
    with pytest.raises(ValueError, match="target_aware_embedding"):
        load_model(trainer.model, tmp_path, weights="model")


def test_maybe_save_waits_for_the_interval(make_trainer, tmp_path):
    trainer = make_trainer()
    assert not Checkpointer(tmp_path, every_min=60).maybe_save(trainer)
    assert Checkpointer(tmp_path, every_min=0).maybe_save(trainer)
    assert (tmp_path / "last.pt").exists()


def test_slurm_signal_stops_and_saves(make_trainer, tables, tmp_path):
    trainer = make_trainer()
    checkpointer = Checkpointer(tmp_path)
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGUSR2, signal.SIGINT)}
    try:
        checkpointer.install_signal_handlers(trainer)
        os.kill(os.getpid(), signal.SIGUSR2)  # what SLURM sends before the limit
        status = trainer.fit(
            tables(), n_epochs=1, steps_per_epoch=3, checkpointer=checkpointer
        )
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)

    assert status == "stopped"
    assert (tmp_path / "last.pt").exists()
    assert (tmp_path / "model.pt").exists()  # the weights so far, for evaluation


@pytest.mark.parametrize("use_target_aware_embedding", [True, False])
def test_weights_load_only_into_the_same_target_embedding_setting(
    tmp_path, use_target_aware_embedding
):
    saved = tiny_model(use_target_aware_embedding=use_target_aware_embedding)
    torch.save({"model": saved.state_dict(), "step": 5}, tmp_path / "model.pt")
    same = tiny_model(use_target_aware_embedding=use_target_aware_embedding)
    assert load_model(same, tmp_path, "model") == 5
    # The other setting has (or lacks) y_embed_in, so strict loading fails.
    other = tiny_model(use_target_aware_embedding=not use_target_aware_embedding)
    with pytest.raises(RuntimeError, match="y_embed_in"):
        load_model(other, tmp_path, "model")
