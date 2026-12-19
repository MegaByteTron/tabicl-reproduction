import os
import signal
import subprocess
import sys
import textwrap
from functools import partial

import lightning as L
import pandas as pd
import pytest
import schedulefree
import torch
import yaml
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import WandbLogger

from tabicl_reproduction.data import load_data
from tabicl_reproduction.training.callbacks import RNGStateCallback
from tabicl_reproduction.training.evaluator import Evaluator
from tabicl_reproduction.training.optim import (
    constant_schedule,
    muon_adamw,
    warmup_cosine,
)
from tabicl_reproduction.training.train import (
    Experiment,
    resolve_precision,
    resolve_resume,
    train,
)

from .conftest import tiny_model

TRAINER = partial(
    L.Trainer, accelerator="cpu", enable_progress_bar=False, enable_model_summary=False
)
OPTIMIZERS = {
    "adamw_sf": partial(schedulefree.AdamWScheduleFree, lr=1e-2),
    "adamw": partial(torch.optim.AdamW, lr=1e-3),
    "muon": partial(muon_adamw, lr=1e-3),
}
SCHEDULERS = {"constant": constant_schedule, "warmup_cosine": warmup_cosine}


def tiny_data(num_workers: int = 0, max_features: int = 4, group_size: int = 1):
    return load_data(
        "prior",
        n_samples=64,
        max_features=max_features,
        num_workers=num_workers,
        group_size=group_size,
    )


def run(run_dir, optimizer="adamw", scheduler="constant", data=None, **kwargs):
    fields = dict(
        max_steps=4,
        accum_steps=2,
        eval_every_n_steps=2,
        log_every_n_steps=1,
        checkpoint_every_n_steps=2,
        run_dir=str(run_dir),
    ) | kwargs.pop("experiment", {})
    experiment = Experiment(**fields)
    return train(
        experiment,
        tiny_model(),
        OPTIMIZERS[optimizer],
        SCHEDULERS[scheduler],
        tiny_data() if data is None else data,
        trainer=kwargs.pop("trainer", TRAINER),
        **kwargs,
    )


def metrics(run_dir) -> pd.DataFrame:
    return pd.read_csv(run_dir / "metrics.csv")


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("scheduler", SCHEDULERS)
def test_every_option_runs(tmp_path, optimizer, scheduler):
    trainer = run(tmp_path, optimizer, scheduler)

    assert trainer.global_step == 4
    assert (tmp_path / "checkpoints" / "last.ckpt").exists()
    logged = metrics(tmp_path)
    assert logged["step"].max() == 4
    assert {"train/loss", "time/data", "epoch/loss"} <= set(logged.columns)
    # No evaluator, no best checkpoint; and on_exception.ckpt is removed at the end.
    assert sorted(p.name for p in (tmp_path / "checkpoints").iterdir()) == ["last.ckpt"]


def test_evaluator_logs_and_saves_best(tmp_path, make_sample):
    evaluator = partial(Evaluator, tables=[make_sample(), make_sample()])
    run(tmp_path, evaluator=evaluator)

    logged = metrics(tmp_path)
    assert logged["eval/log_loss"].dropna().tolist() != []
    assert logged["eval/log_loss"].notna().sum() == 2  # every 2 of 4 steps
    assert (tmp_path / "checkpoints" / "best.ckpt").exists()
    rows = pd.read_json(tmp_path / "eval_datasets.jsonl", lines=True)
    assert rows["step"].tolist() == [2, 2, 4, 4]


def test_resume_continues_step_and_counters(tmp_path):
    run(tmp_path / "first", experiment={"max_steps": 2})
    trainer = run(
        tmp_path / "second", experiment={"max_steps": 4, "resume": str(tmp_path / "first")}
    )  # fmt: skip

    assert trainer.global_step == 4
    assert trainer.lightning_module.tables_seen == 8  # 2 + 2 steps of 2 tables
    assert metrics(tmp_path / "second")["step"].min() > 2


def test_resume_from_a_checkpoint_file(tmp_path):
    run(tmp_path / "first", experiment={"max_steps": 2})
    ckpt = tmp_path / "first" / "checkpoints" / "last.ckpt"
    trainer = run(tmp_path / "second", experiment={"resume": str(ckpt)})
    assert trainer.global_step == 4


def test_resume_restores_rng_before_training(tmp_path):
    seen = {}

    class Probe(Callback):
        # Runs after the callbacks are restored and before the DataLoader
        # iterator (and so the workers' seeds) is created.
        def on_fit_start(self, trainer, pl_module):
            seen["rng"] = torch.get_rng_state()

    first = L.Trainer(
        accelerator="cpu", max_steps=1, callbacks=[RNGStateCallback()],
        enable_progress_bar=False, logger=False, enable_checkpointing=False,
        enable_model_summary=False,
    )  # fmt: skip
    from tabicl_reproduction.training.module import TabICLModule

    def module():
        return TabICLModule(tiny_model(), OPTIMIZERS["adamw"], constant_schedule, 4)

    first.fit(module(), tiny_data())
    first.save_checkpoint(tmp_path / "rng.ckpt")
    expected = torch.get_rng_state()

    torch.manual_seed(123)  # a different state, which resuming must replace
    second = L.Trainer(
        accelerator="cpu", max_steps=2, callbacks=[RNGStateCallback(), Probe()],
        enable_progress_bar=False, logger=False, enable_checkpointing=False,
        enable_model_summary=False,
    )  # fmt: skip
    second.fit(module(), tiny_data(), ckpt_path=str(tmp_path / "rng.ckpt"))
    assert torch.equal(seen["rng"], expected)


def test_resume_with_workers_does_not_repeat_tables(tmp_path):
    # Tables come from DataLoader workers, as on the cluster. Their seeds come
    # from the torch generator when the iterator is created, so it must be
    # restored before that.
    options = {"max_steps": 2, "eval_every_n_steps": 2}

    def first_tables(trainer_dir):
        logged = metrics(trainer_dir).dropna(subset=["prior/n_features"])
        return logged.filter(like="prior/").head(3).to_numpy().tolist()

    data = partial(tiny_data, num_workers=2, max_features=50)
    run(tmp_path / "first", data=data(), experiment=options)
    resumed = options | {"resume": str(tmp_path / "first"), "max_steps": 4}
    run(tmp_path / "resumed", data=data(), experiment=resumed)

    assert first_tables(tmp_path / "resumed") != first_tables(tmp_path / "first")


def test_checkpoint_loads_with_weights_only(tmp_path):
    run(tmp_path, "adamw_sf")
    state = torch.load(
        tmp_path / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=True
    )
    assert state["global_step"] == 4
    assert "eval_state_dict" in state and "RNGStateCallback" in state["callbacks"]


def test_wandb_logger_disabled_mode(tmp_path, make_sample, monkeypatch):
    monkeypatch.setenv("WANDB_SILENT", "true")
    evaluator = partial(Evaluator, tables=[make_sample()])
    logger = partial(WandbLogger, project="test", mode="disabled")
    run(tmp_path, evaluator=evaluator, logger=logger)
    assert (tmp_path / "metrics.csv").exists()


def test_sigterm_saves_on_exception_checkpoint(tmp_path):
    script = textwrap.dedent(
        """
        import sys
        from functools import partial
        import lightning as L
        import torch
        from tests.training.conftest import tiny_model
        from tabicl_reproduction.data import load_data
        from tabicl_reproduction.training.optim import constant_schedule
        from tabicl_reproduction.training.train import Experiment, train

        class Announce(torch.utils.data.IterableDataset):
            def __iter__(self):
                source = iter(load_data("prior", n_samples=64, max_features=4))
                for i, table in enumerate(source):
                    if i == 4:
                        print("STARTED", flush=True)
                    yield table

        experiment = Experiment(
            max_steps=100000, accum_steps=1, eval_every_n_steps=1000,
            run_dir=sys.argv[1],
        )
        train(
            experiment, tiny_model(), partial(torch.optim.AdamW, lr=1e-3),
            constant_schedule,
            torch.utils.data.DataLoader(Announce(), batch_size=None),
            trainer=partial(
                L.Trainer, accelerator="cpu", enable_progress_bar=False,
                enable_model_summary=False,
            ),
        )
        """
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)],
        stdout=subprocess.PIPE, text=True, env=os.environ | {"PYTHONPATH": "."},
    )  # fmt: skip
    try:
        assert process.stdout is not None
        for line in process.stdout:
            if line.strip() == "STARTED":
                break
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=60)
    finally:
        process.kill()

    ckpt = tmp_path / "checkpoints" / "on_exception.ckpt"
    assert ckpt.exists()
    step = torch.load(ckpt, weights_only=True)["global_step"]
    assert step >= 1
    # A run directory resumes from it.
    assert resolve_resume(str(tmp_path)) == str(ckpt)
    trainer = run(
        tmp_path / "resumed",
        experiment={"max_steps": step + 2, "accum_steps": 1, "resume": str(tmp_path)},
    )
    assert trainer.global_step == step + 2


def test_resolve_resume(tmp_path):
    assert resolve_resume(None) is None
    assert resolve_resume("some/file.ckpt") == "some/file.ckpt"
    with pytest.raises(FileNotFoundError):
        resolve_resume(str(tmp_path))
    (tmp_path / "checkpoints").mkdir()
    last = tmp_path / "checkpoints" / "last.ckpt"
    exception = tmp_path / "checkpoints" / "on_exception.ckpt"
    last.touch()
    assert resolve_resume(str(tmp_path)) == str(last)
    os.utime(last, (1, 1))
    exception.touch()
    assert resolve_resume(str(tmp_path)) == str(exception)


def test_resolve_precision():
    assert resolve_precision("fp32") == "32-true"
    assert resolve_precision("bf16") == "bf16-mixed"
    assert resolve_precision("auto") in ("32-true", "bf16-mixed")
    assert resolve_precision("bf16-true") == "bf16-true"
    with pytest.raises(ValueError, match="fp16"):
        resolve_precision("16-mixed")


@pytest.mark.parametrize("accum_steps", [1, 2])
def test_save_every_names_checkpoints_by_optimizer_step(tmp_path, accum_steps):
    run(
        tmp_path,
        experiment={
            "max_steps": 20,
            "accum_steps": accum_steps,
            "save_every": 10,
            "eval_every_n_steps": 5,
            "checkpoint_every_n_steps": 5,
        },
    )

    names = sorted(p.name for p in (tmp_path / "checkpoints").iterdir())
    assert names == ["last.ckpt", "step_10.ckpt", "step_20.ckpt"]
    for step in (10, 20):
        saved = torch.load(
            tmp_path / "checkpoints" / f"step_{step}.ckpt", weights_only=True
        )
        assert saved["global_step"] == step


def test_no_step_checkpoints_by_default(tmp_path):
    run(tmp_path)
    assert not list((tmp_path / "checkpoints").glob("step_*"))


def test_checkpoints_store_the_seed(tmp_path):
    run(tmp_path, experiment={"seed": 7, "save_every": 2})
    for name in ("last", "step_2"):
        saved = torch.load(tmp_path / "checkpoints" / f"{name}.ckpt", weights_only=True)
        assert saved["seed"] == 7


def test_resume_with_another_seed_raises(tmp_path):
    run(tmp_path / "first", experiment={"max_steps": 2, "seed": 1})
    with pytest.raises(ValueError, match="trained with seed 1, not 2"):
        run(
            tmp_path / "second",
            experiment={"seed": 2, "resume": str(tmp_path / "first")},
        )
    # The same seed resumes.
    trainer = run(
        tmp_path / "third", experiment={"seed": 1, "resume": str(tmp_path / "first")}
    )
    assert trainer.global_step == 4


def test_new_run_refuses_a_used_folder(tmp_path):
    run(tmp_path, experiment={"max_steps": 2})
    with pytest.raises(FileExistsError, match="already has a run"):
        run(tmp_path)
    # Resuming in the same folder is allowed.
    trainer = run(tmp_path, experiment={"resume": str(tmp_path)})
    assert trainer.global_step == 4


def test_groups_train_save_and_resume(tmp_path):
    # 4 tables per forward pass, 2 passes per update: 8 tables per update.
    options = {"max_steps": 2, "save_every": 2}
    run(tmp_path / "first", data=tiny_data(group_size=4), experiment=options)
    saved = torch.load(
        tmp_path / "first" / "checkpoints" / "step_2.ckpt", weights_only=True
    )
    assert saved["global_step"] == 2
    assert saved["tabicl_state"]["tables_seen"] == 16

    resumed = run(
        tmp_path / "second",
        data=tiny_data(group_size=4),
        experiment={"max_steps": 4, "resume": str(tmp_path / "first")},
    )
    assert resumed.global_step == 4
    assert resumed.lightning_module.tables_seen == 32
    logged = metrics(tmp_path / "second").dropna(subset=["progress/tables_seen"])
    assert logged["progress/tables_seen"].tolist() == [24, 32]


def test_workers_produce_groups(tmp_path):
    trainer = run(
        tmp_path,
        data=tiny_data(num_workers=2, group_size=3),
        experiment={"max_steps": 2, "accum_steps": 1},
    )
    assert trainer.lightning_module.tables_seen == 6


def test_tables_per_update_is_logged_in_the_config(tmp_path):
    run(tmp_path, data=tiny_data(group_size=4), config={"data": {"group_size": 4}})
    hparams = yaml.safe_load((tmp_path / "hparams.yaml").read_text())
    assert hparams["tables_per_update"] == 8  # 4 tables x 2 forward passes
    assert hparams["data"] == {"group_size": 4}

    # Without a config, and with single tables, it is still recorded.
    run(tmp_path / "plain")
    hparams = yaml.safe_load((tmp_path / "plain" / "hparams.yaml").read_text())
    assert hparams["tables_per_update"] == 2
