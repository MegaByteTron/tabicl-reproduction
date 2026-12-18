"""The command line, run as a subprocess from the repo root (no network)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FAST_RUN = [
    "model=tiny",
    "experiment.max_steps=2",
    "experiment.accum_steps=1",
    "experiment.eval_every_n_steps=1",
    "experiment.checkpoint_every_n_steps=1",
    "trainer.accelerator=cpu",
    "data.num_workers=0",
    "data.n_samples=64",
    "data.max_samples=100",
    "data.max_features=4",
]


def run_script(script: str, *args: str, **env: str):
    return subprocess.run(
        [sys.executable, "-m", f"scripts.{script}", *args],
        cwd=ROOT,
        env=os.environ | {"WANDB_MODE": "disabled"} | env,
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.mark.parametrize("logger", ["none", "wandb"])
def test_train_writes_the_run_folder(tmp_path, logger):
    run_dir = tmp_path / "run"
    result = run_script(
        "train", *FAST_RUN, f"logger={logger}", f"hydra.run.dir={run_dir}"
    )

    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert (run_dir / "metrics.csv").exists()
    assert (run_dir / "checkpoints" / "last.ckpt").exists()
    assert (run_dir / ".hydra" / "config.yaml").exists()
    assert (run_dir / "hparams.yaml").exists()  # the resolved config, for the loggers


def test_resume_continues_at_the_saved_step(tmp_path):
    import pandas as pd

    first, second = tmp_path / "first", tmp_path / "second"
    args = [*FAST_RUN, "logger=none"]
    assert run_script("train", *args, f"hydra.run.dir={first}").returncode == 0
    args = [a for a in args if a != "experiment.max_steps=2"]
    result = run_script(
        "train",
        *args,
        "experiment.max_steps=4",
        f"experiment.resume={first}",
        f"hydra.run.dir={second}",
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    steps = pd.read_csv(second / "metrics.csv")["step"]
    assert (steps >= 2).all()  # no restart from step 0


def test_evaluate_help_and_config():
    result = run_script("evaluate", "--cfg", "job", "model=tiny")
    assert result.returncode == 0, result.stderr[-2000:]
    assert "checkpoint: ???" in result.stdout
    assert "evaluator" in result.stdout
    assert run_script("train", "--help").returncode == 0
