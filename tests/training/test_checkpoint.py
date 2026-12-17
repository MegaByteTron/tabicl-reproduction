import os
import signal

import pytest
import torch

from tabicl_reproduction.training import Checkpointer, load_model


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
    assert set(torch.load(tmp_path / "model.pt", weights_only=True)) == {
        "model",
        "step",
        "target_aware_embedding",
    }


@pytest.mark.parametrize(
    "saved", [True, False, None], ids=["full", "ablation", "legacy"]
)
def test_model_variant_checkpoint_compatibility(
    make_trainer, make_sample, tmp_path, saved
):
    enabled = True if saved is None else saved
    trainer = make_trainer(target_aware_embedding=enabled, accum_steps=1)
    trainer.train_step(make_sample())
    checkpointer = Checkpointer(tmp_path)
    checkpointer.update_best(trainer, {"eval/log_loss": 0.5})
    checkpointer.save(trainer)
    checkpointer.save_model(trainer)

    for name in ("last.pt", "best.pt", "model.pt"):
        path = tmp_path / name
        state = torch.load(path, weights_only=True)
        assert state["target_aware_embedding"] is enabled
        if saved is None:
            del state["target_aware_embedding"]
            torch.save(state, path)

        restored = make_trainer(target_aware_embedding=enabled)
        incompatible = make_trainer(target_aware_embedding=not enabled)
        before = incompatible.model.x_embed.weight.detach().clone()
        if name == "last.pt":
            checkpointer.load(restored, path)
            assert restored.step == trainer.step
            assert restored.optimizer.state_dict()["state"]
            with pytest.raises(ValueError, match="target_aware_embedding"):
                checkpointer.load(incompatible, path)
        else:
            assert load_model(restored.model, path) == trainer.step
            with pytest.raises(ValueError, match="target_aware_embedding"):
                load_model(incompatible.model, path)

        torch.testing.assert_close(
            restored.model.state_dict(), trainer.model.state_dict()
        )
        torch.testing.assert_close(incompatible.model.x_embed.weight, before)


def test_best_follows_the_monitored_metric(make_trainer, tmp_path):
    trainer = make_trainer()
    checkpointer = Checkpointer(tmp_path, monitor="eval/log_loss", mode="min")

    assert checkpointer.update_best(trainer, {"eval/log_loss": 0.5})
    assert not checkpointer.update_best(trainer, {"eval/log_loss": 0.7})
    assert not checkpointer.update_best(trainer, {"other": 0.1})
    assert checkpointer.update_best(trainer, {"eval/log_loss": 0.4})

    best = torch.load(tmp_path / "best.pt", weights_only=True)
    assert best["eval/log_loss"] == 0.4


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
