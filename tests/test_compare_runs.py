"""scripts.compare_runs: the summary of fake run folders."""

import pandas as pd
import pytest
import yaml
from scripts.compare_runs import main, summarize


def fake_run(path, speeds, config=None, gpu=None):
    """Run folder with one logged window per speed (steps 10, 20, ...)."""
    (path / ".hydra").mkdir(parents=True)
    if config is not None:
        (path / ".hydra" / "config.yaml").write_text(yaml.safe_dump(config))
    rows = {
        "step": [10 * (i + 1) for i in range(len(speeds))],
        "speed/tables_per_sec": speeds,
        "time/data": [1.0 + i for i in range(len(speeds))],
        "time/compute": [10.0 * (i + 1) for i in range(len(speeds))],
    }
    if gpu is not None:
        rows["gpu/mem_peak_gb"] = gpu
    frame = pd.DataFrame(rows)
    # Lightning also writes rows without these metrics (epoch summaries).
    frame = pd.concat([frame, pd.DataFrame({"step": [99], "epoch/loss": [1.0]})])
    frame.to_csv(path / "metrics.csv", index=False)


CONFIG = {"data": {"group_size": 4}, "experiment": {"accum_steps": 2}}


def test_summary_skips_the_first_window(tmp_path):
    fake_run(tmp_path / "a", [1.0, 30.0, 10.0, 20.0], CONFIG, gpu=[9.0, 3.0, 5.0, 4.0])
    row = summarize(tmp_path / "a")
    assert (row["group_size"], row["accum_steps"], row["tables/update"]) == (4, 2, 8)
    assert row["tables_per_sec"] == 20.0  # median of 30, 10, 20
    assert row["gpu_mem_peak_gb"] == 5.0  # max over the same windows
    assert row["time_data"] == 3.0 and row["time_compute"] == 30.0


def test_missing_gpu_and_missing_config_keys_are_blank(tmp_path):
    fake_run(tmp_path / "cpu", [1.0, 2.0, 4.0], {"experiment": {}})
    row = summarize(tmp_path / "cpu")
    assert row["group_size"] == 1  # run from before groups existed
    assert row["accum_steps"] is None and row["tables/update"] is None
    assert row["gpu_mem_peak_gb"] is None
    assert row["tables_per_sec"] == 3.0


def test_one_window_leaves_nothing_to_summarize(tmp_path):
    fake_run(tmp_path / "short", [5.0], CONFIG)
    assert summarize(tmp_path / "short")["tables_per_sec"] is None


def test_prints_one_row_per_run(tmp_path, capsys):
    fake_run(
        tmp_path / "g1_a8",
        [1.0, 2.0, 2.0],
        {"data": {"group_size": 1}, "experiment": {"accum_steps": 8}},
    )
    fake_run(tmp_path / "g4_a2", [1.0, 6.0, 6.0], CONFIG)
    main([str(tmp_path / "g1_a8"), str(tmp_path / "g4_a2")])

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    assert "tables_per_sec" in lines[0]
    assert lines[1].split()[:4] == ["g1_a8", "1", "8", "8"]
    assert lines[2].split()[:4] == ["g4_a2", "4", "2", "8"]


def test_needs_at_least_one_run():
    with pytest.raises(SystemExit):
        main([])
