import json
import sys

import pytest
from hydra_zen import save_as_yaml
from omegaconf import OmegaConf

from tabicl_reproduction.cluster import status


def window(step, n_rows=500.0, **extra):
    """One row logged every log_every steps."""
    return {
        "step": step,
        "train/loss": 0.9 - 0.1 * step,
        "train/skipped_steps": 0,
        "time/data": 1.0,
        "time/compute": 3.0,
        "time/train_total": 1800.0 * step,
        "gpu/mem_peak_gb": 2.0 + step,
        "prior/n_rows": n_rows + step,
        "prior/n_features": 10.0,
        "prior/n_classes": 3.0,
    } | extra


def fake_run(run_dir, rows=None, *, seed=42, started=True, finished=True, **switches):
    """A run of 4 steps with weights every 2; rows default to steps 2 to 10."""
    (run_dir / ".hydra").mkdir(parents=True)
    config = {
        "cfg": {"seed": seed},
        "model": switches,
        "epochs": 2,
        "steps_per_epoch": 2,
        "save_every": 2,
    }
    save_as_yaml(OmegaConf.create(config), run_dir / ".hydra" / "config.yaml")
    if not started:
        return
    info = {"commit": "abc1234", "gpu": "A100", "slurm_job_id": "123", "num_workers": 8}
    if finished:
        info["status"] = "finished"
    (run_dir / "run.json").write_text(json.dumps(info))
    rows = [window(step) for step in range(2, 12, 2)] if rows is None else rows
    rows = [*rows, {"step": 4, "epoch/loss": 0.5}]  # an epoch-end row
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for step in (2, 4):
        (run_dir / f"step_{step}.pt").touch()


def test_run_status(tmp_path):
    fake_run(tmp_path / "run", use_qassmax=False)
    row = status.run_status(tmp_path / "run")
    assert (row["method"], row["seed"], row["status"]) == ("no_qassmax", 42, "finished")
    assert (row["step"], row["step_files"], row["skipped_steps"]) == (10, "2/2", 0)
    assert (row["loss"], row["hours"], row["data_wait_%"]) == (0.3, 5.0, 25.0)
    assert (row["gpu_mem_gb"], row["workers"], row["job"]) == (12.0, 8, "123")


def test_the_current_state_is_the_last_row_written(tmp_path):
    # Stopped at step 6, then resumed from a last.pt of step 4: step 6 again.
    rows = [
        window(2),
        window(4),
        window(6),
        window(6, event="stopped"),
        window(6, n_rows=501.0),
    ]
    fake_run(tmp_path / "run", rows, finished=False)
    row = status.run_status(tmp_path / "run")
    assert (row["status"], row["step"]) == ("running or crashed", 6)
    assert list(row["tables"].index) == [2, 4, 6]
    assert row["tables"].loc[6, "prior/n_rows"] == 507.0


def test_runs_that_have_not_logged_yet(tmp_path):
    fake_run(tmp_path / "queued", started=False)
    fake_run(tmp_path / "epoch_rows_only", rows=[], finished=False)
    queued = status.run_status(tmp_path / "queued")
    assert (queued["status"], queued["step"]) == ("queued or failed at start", 0)
    started = status.run_status(tmp_path / "epoch_rows_only")
    assert (started["status"], started["loss"]) == ("running or crashed", None)


def test_pairing_compares_every_common_step(tmp_path):
    fake_run(tmp_path / "full" / "seed_42")
    fake_run(tmp_path / "no_qassmax" / "seed_42", use_qassmax=False)
    fake_run(tmp_path / "full" / "seed_43", seed=43)
    # Other tables from step 6 on, as after a resume with workers.
    rows = [window(step, 500.0 if step < 6 else 600.0) for step in range(2, 12, 2)]
    fake_run(tmp_path / "no_qassmax" / "seed_43", rows, seed=43, use_qassmax=False)
    fake_run(tmp_path / "full" / "seed_44", seed=44)
    fake_run(tmp_path / "no_qassmax" / "seed_44", seed=44, started=False)
    paths = sorted(tmp_path.rglob(".hydra/config.yaml"))
    rows = [status.run_status(path.parent.parent) for path in paths]
    assert status.pairing(rows) == [
        "seed 42: the 2 runs saw the same prior tables at all 5 common logged steps",
        "seed 43: DIFFERENT prior tables from step 6 on "
        "(after a resume, or another number of workers?)",
        "seed 44: no step logged by every run yet",
    ]


def test_main_prints_one_row_per_run(tmp_path, monkeypatch, capsys):
    fake_run(tmp_path / "full" / "seed_42")
    fake_run(tmp_path / "no_qassmax" / "seed_42", started=False, use_qassmax=False)
    monkeypatch.setattr(sys, "argv", ["status", str(tmp_path)])
    status.main()
    out = capsys.readouterr().out
    assert "full/seed_42" in out and "finished" in out
    assert "queued or failed at start" in out

    monkeypatch.setattr(sys, "argv", ["status", str(tmp_path / "empty")])
    with pytest.raises(SystemExit, match="No runs"):
        status.main()
