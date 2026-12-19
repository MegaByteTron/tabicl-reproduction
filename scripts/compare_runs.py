"""Compare the speed of training runs (group_size / accum_steps benchmark).

uv run python -m scripts.compare_runs <run dir> [<run dir> ...]

One row per run, from its metrics.csv and .hydra/config.yaml. The first logged
window is skipped: it includes startup (worker spawn, CUDA warm-up).
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

# Column in the table: (metric in metrics.csv, how to combine the windows).
METRICS = {
    "tables_per_sec": ("speed/tables_per_sec", "median"),
    "gpu_mem_peak_gb": ("gpu/mem_peak_gb", "max"),
    "time_data": ("time/data", "median"),
    "time_compute": ("time/compute", "median"),
}


def read_settings(run_dir: Path) -> tuple[int | None, int | None]:
    """(group_size, accum_steps) from the run's Hydra config; None if absent.

    Runs from before groups existed have no group_size: they used single tables.
    """
    config = yaml.safe_load((run_dir / ".hydra" / "config.yaml").read_text()) or {}
    group_size = (config.get("data") or {}).get("group_size", 1)
    accum_steps = (config.get("experiment") or {}).get("accum_steps")
    return group_size, accum_steps


def summarize(run_dir: Path) -> dict[str, object]:
    """One table row for a run."""
    group_size, accum_steps = read_settings(run_dir)
    metrics = pd.read_csv(run_dir / "metrics.csv")
    # Logged windows are the rows that carry a speed value; skip the first.
    windows = metrics.dropna(subset=["speed/tables_per_sec"]).iloc[1:]

    row: dict[str, object] = {
        "run": run_dir.name,
        "group_size": group_size,
        "accum_steps": accum_steps,
        "tables/update": (
            group_size * accum_steps if group_size and accum_steps else None
        ),
    }
    for name, (metric, how) in METRICS.items():
        # No gpu/mem_peak_gb on the CPU: leave the cell blank.
        column = windows[metric] if metric in windows else pd.Series(dtype=float)
        row[name] = getattr(column, how)() if column.notna().any() else None
    return row


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", type=Path, help="run directories")
    args = parser.parse_args(argv)

    table = pd.DataFrame([summarize(run) for run in args.runs])
    # A column with a None is an object column, which na_rep does not blank;
    # as numbers, the None become NaN and print empty.
    for column in table.columns.drop("run"):
        table[column] = pd.to_numeric(table[column])
    print(table.to_string(index=False, na_rep="", float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
