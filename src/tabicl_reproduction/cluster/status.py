"""Status of training runs, for the MS2 pilot and final runs.

    python -m tabicl_reproduction.cluster.status runs

Prints one row per run folder below the given folder (every folder with a
.hydra/config.yaml, so queued runs too): progress, step files, skipped steps,
training time, time spent waiting for data and peak GPU memory. Then checks
that the runs of one seed saw the same prior tables at every logged step, so
the methods are compared on the same data.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from hydra_zen import load_from_yaml
from omegaconf import OmegaConf

from tabicl_reproduction.score import method_name

# Logged averages of the prior tables, compared between the runs of one seed.
PRIOR = ["prior/n_rows", "prior/n_features", "prior/n_classes"]


def training_rows(run_dir: Path) -> pd.DataFrame:
    """The rows logged every log_every steps, in the order they were written."""
    path = run_dir / "metrics.jsonl"
    if not path.exists() or not path.stat().st_size:
        return pd.DataFrame()
    metrics = pd.read_json(path, lines=True)
    if "time/data" not in metrics:
        return pd.DataFrame()  # only epoch-end rows so far
    rows = metrics[metrics["time/data"].notna()]
    if "event" in rows:
        rows = rows[rows["event"].isna()]  # a stop logs a partial window
    return rows


def run_status(run_dir: Path) -> dict[str, Any]:
    """One run's progress, health and cost, from its run.json, config and metrics."""
    config = load_from_yaml(run_dir / ".hydra" / "config.yaml")
    info_path = run_dir / "run.json"
    # run.json is written when the job starts and gets a status at the end.
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    status = "queued or failed at start" if not info else "running or crashed"
    save_every = OmegaConf.select(config, "save_every", default=0)
    n_steps = config.epochs * config.steps_per_epoch
    row = {
        "run": str(run_dir),
        "method": method_name(config.model),
        "seed": config.cfg.seed,
        "status": info.get("status", status),
        "step": 0,
        "step_files": f"{len(list(run_dir.glob('step_*.pt')))}"
        f"/{n_steps // save_every if save_every else 0}",
        "skipped_steps": None,
        "loss": None,
        "hours": None,
        "data_wait_%": None,
        "gpu_mem_gb": None,
        "gpu": info.get("gpu"),
        "workers": info.get("num_workers"),
        "commit": info.get("commit"),
        "job": info.get("slurm_job_id"),
        "tables": pd.DataFrame(columns=PRIOR),
    }
    rows = training_rows(run_dir)
    if rows.empty:
        return row
    # The last row written is the current state, also after a resume from an
    # older last.pt (which logs some steps again).
    last = rows.iloc[-1]
    data, compute = rows["time/data"].sum(), rows["time/compute"].sum()
    row |= {
        "step": int(last["step"]),
        "skipped_steps": int(last["train/skipped_steps"]),
        "loss": round(float(rows["train/loss"].tail(10).mean()), 3),
        "hours": round(float(last["time/train_total"]) / 3600, 2),
        "tables": rows.drop_duplicates("step", keep="last").set_index("step")[PRIOR],
    }
    if data + compute > 0:
        row["data_wait_%"] = round(100 * float(data / (data + compute)), 1)
    if "gpu/mem_peak_gb" in rows:
        row["gpu_mem_gb"] = round(float(rows["gpu/mem_peak_gb"].max()), 1)
    return row


def pairing(rows: list[dict[str, Any]]) -> list[str]:
    """For each seed with several runs: did they see the same prior tables?"""
    lines = []
    for seed in sorted({row["seed"] for row in rows}):
        runs = [row for row in rows if row["seed"] == seed]
        if len(runs) < 2:
            continue
        common = sorted(set.intersection(*(set(row["tables"].index) for row in runs)))
        if not common:
            lines.append(f"seed {seed}: no step logged by every run yet")
            continue
        first = runs[0]["tables"].loc[common]
        differ = [
            step
            for row in runs[1:]
            for step in common
            if not first.loc[step].equals(row["tables"].loc[step])
        ]
        if not differ:
            lines.append(
                f"seed {seed}: the {len(runs)} runs saw the same prior tables "
                f"at all {len(common)} common logged steps"
            )
        else:
            lines.append(
                f"seed {seed}: DIFFERENT prior tables from step {min(differ)} on "
                f"(after a resume, or another number of workers?)"
            )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Status of training runs.")
    parser.add_argument("folder", type=Path, help="e.g. runs")
    args = parser.parse_args()
    run_dirs = sorted(
        path.parent.parent for path in args.folder.rglob(".hydra/config.yaml")
    )
    if not run_dirs:
        raise SystemExit(f"No runs below {args.folder}")
    rows = [run_status(run_dir) for run_dir in run_dirs]
    for row, run_dir in zip(rows, run_dirs, strict=True):
        row["run"] = str(run_dir.relative_to(args.folder))
    table = pd.DataFrame(rows).drop(columns="tables")
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(table.to_string(index=False))
    print("\n".join(pairing(rows)))


if __name__ == "__main__":
    main()
