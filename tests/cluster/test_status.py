import json
import sys

import pytest
from hydra_zen import save_as_yaml
from omegaconf import OmegaConf

from tabicl_reproduction.cluster import status


def fake_run(run_dir, *, seed=42, n_rows=500.0, finished=True, **switches):
    """A run of 4 steps with weights every 2, logged every 2 steps."""
    (run_dir / ".hydra").mkdir(parents=True)
    config = {
        "cfg": {"seed": seed},
        "model": switches,
        "epochs": 2,
        "steps_per_epoch": 2,
        "save_every": 2,
    }
    save_as_yaml(OmegaConf.create(config), run_dir / ".hydra" / "config.yaml")
    info = {"commit": "abc1234", "gpu": "NVIDIA A100", "slurm_job_id": "123"}
    if finished:
        info["status"] = "finished"
    (run_dir / "run.json").write_text(json.dumps(info))
    rows = [
        {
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
        }
        for step in range(2, 12, 2)
    ]
    rows.append({"step": 4, "epoch/loss": 0.5})  # an epoch-end row
    lines = "\n".join(json.dumps(row) for row in rows)
    (run_dir / "metrics.jsonl").write_text(lines + "\n")
    for step in (2, 4):
        (run_dir / f"step_{step}.pt").touch()


def test_run_status(tmp_path):
    fake_run(tmp_path / "run", use_qassmax=False)
    row = status.run_status(tmp_path / "run")
    assert (row["method"], row["seed"], row["status"]) == ("no_qassmax", 42, "finished")
    assert (row["step"], row["step_files"], row["skipped_steps"]) == (10, "2/2", 0)
    assert (row["loss"], row["hours"], row["data_wait_%"]) == (0.3, 5.0, 25.0)
    assert (row["gpu_mem_gb"], row["job"]) == (12.0, "123")


def test_a_run_that_has_not_logged_yet(tmp_path):
    fake_run(tmp_path / "run", finished=False)
    (tmp_path / "run" / "metrics.jsonl").write_text("")
    row = status.run_status(tmp_path / "run")
    assert (row["status"], row["step"], row["loss"]) == ("running or crashed", 0, None)


def test_pairing_finds_runs_that_saw_other_tables(tmp_path):
    fake_run(tmp_path / "full" / "seed_42")
    fake_run(tmp_path / "no_qassmax" / "seed_42", use_qassmax=False)
    fake_run(tmp_path / "full" / "seed_43", seed=43)
    fake_run(
        tmp_path / "no_qassmax" / "seed_43", seed=43, n_rows=600.0, use_qassmax=False
    )
    rows = [status.run_status(p.parent) for p in sorted(tmp_path.rglob("run.json"))]
    assert status.pairing(rows) == [
        "seed 42: the 2 runs saw the same prior tables",
        "seed 43: DIFFERENT prior tables in full, no_qassmax",
    ]


def test_main_prints_one_row_per_run(tmp_path, monkeypatch, capsys):
    fake_run(tmp_path / "full" / "seed_42")
    monkeypatch.setattr(sys, "argv", ["status", str(tmp_path)])
    status.main()
    out = capsys.readouterr().out
    assert "full/seed_42" in out and "finished" in out

    monkeypatch.setattr(sys, "argv", ["status", str(tmp_path / "empty")])
    with pytest.raises(SystemExit, match="No runs"):
        status.main()
