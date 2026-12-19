"""Status of training runs, for the MS2 pilot and final runs.

    python -m tabicl_reproduction.cluster.status runs

Prints one row per run folder below the given folder (every folder with a
run.json): progress, step files, skipped steps, training time, time spent
waiting for data and peak GPU memory. Then checks that the runs of one seed
saw the same prior tables, so the methods are compared on the same data.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from hydra_zen import load_from_yaml
from omegaconf import OmegaConf

from tabicl_reproduction.score import method_name

# The first logged rows of these are compared between the runs of one seed.
PRIOR = ["prior/n_rows", "prior/n_features", "prior/n_classes"]
N_PAIRED_ROWS = 5


def run_status(run_dir: Path) -> dict[str, Any]:
    """One run's progress, health and cost, from its run.json, config and metrics."""
    info = json.loads((run_dir / "run.json").read_text())
    config = load_from_yaml(run_dir / ".hydra" / "config.yaml")
    save_every = OmegaConf.select(config, "save_every", default=0)
    n_steps = config.epochs * config.steps_per_epoch
    row = {
        "run": str(run_dir),
        "method": method_name(config.model),
        "seed": config.cfg.seed,
        # run.json gets a status only at the end.
        "status": info.get("status", "running or crashed"),
        "step": 0,
        "step_files": f"{len(list(run_dir.glob('step_*.pt')))}"
        f"/{n_steps // save_every if save_every else 0}",
        "skipped_steps": None,
        "loss": None,
        "hours": None,
        "data_wait_%": None,
        "gpu_mem_gb": None,
        "gpu": info.get("gpu"),
        "commit": info.get("commit"),
        "job": info.get("slurm_job_id"),
        "tables": (),
    }
    path = run_dir / "metrics.jsonl"
    if not path.exists() or not path.stat().st_size:
        return row  # nothing logged yet
    metrics = pd.read_json(path, lines=True)
    # The rows logged every log_every steps; epoch-end rows have no time/data.
    train = metrics[metrics["time/data"].notna()]
    data, compute = train["time/data"].sum(), train["time/compute"].sum()
    row |= {
        "step": int(train["step"].max()),
        "skipped_steps": int(train["train/skipped_steps"].max()),
        "loss": round(float(train["train/loss"].tail(10).mean()), 3),
        "hours": round(float(train["time/train_total"].max()) / 3600, 2),
        "data_wait_%": round(100 * float(data / (data + compute)), 1),
        "tables": tuple(train[PRIOR].head(N_PAIRED_ROWS).to_numpy().ravel()),
    }
    if "gpu/mem_peak_gb" in metrics:
        row["gpu_mem_gb"] = round(float(metrics["gpu/mem_peak_gb"].max()), 1)
    return row


def pairing(rows: list[dict[str, Any]]) -> list[str]:
    """For each seed with several runs: did they all see the same prior tables?"""
    lines = []
    for seed in sorted({row["seed"] for row in rows}):
        runs = [row for row in rows if row["seed"] == seed]
        if len(runs) < 2:
            continue
        logged = [row for row in runs if len(row["tables"]) == 3 * N_PAIRED_ROWS]
        if len(logged) < len(runs):
            lines.append(
                f"seed {seed}: not every run has {N_PAIRED_ROWS} logged rows yet"
            )
        elif len({row["tables"] for row in logged}) == 1:
            lines.append(f"seed {seed}: the {len(runs)} runs saw the same prior tables")
        else:
            names = ", ".join(row["method"] for row in runs)
            lines.append(f"seed {seed}: DIFFERENT prior tables in {names}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Status of training runs.")
    parser.add_argument("folder", type=Path, help="e.g. runs")
    args = parser.parse_args()
    run_dirs = sorted(path.parent for path in args.folder.rglob("run.json"))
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
