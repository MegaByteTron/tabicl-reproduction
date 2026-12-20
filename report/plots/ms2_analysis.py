"""Validate the MS2 inputs without fitting models or aggregating metrics."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from glob import escape
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from hydra_zen import load_from_yaml

from tabicl_reproduction.baselines import BASELINES
from tabicl_reproduction.data.benchmarks import TABPFN_VAL_DATASETS
from tabicl_reproduction.data.needle import N_TEST, SIZES
from tabicl_reproduction.needle_eval import COLUMNS as NEEDLE_COLUMNS
from tabicl_reproduction.results import COLUMNS, DTYPES, METRICS, load_results
from tabicl_reproduction.score import method_name

SEEDS = (42, 43, 44, 45, 46)
FINAL_STEP = 10000
STEPS = tuple(range(1000, FINAL_STEP + 1, 1000))
COMPARISONS = ("no_target_embedding", "no_qassmax")
METHODS = ("full", *COMPARISONS)
NEEDLE_METHODS = ("full", "no_qassmax")
SPLITS = (0, 1)
SOURCE = "tabpfn_val"
TABLE_METADATA = ("n_train", "n_test", "n_features", "n_classes", "data_version")
SCORE_NAME = re.compile(r"(.+)_seed([0-9]+)_step([0-9]+)\.csv")
NEEDLE_KEY = ("method", "seed", "step", "dataset_seed", "n_negative")
TableKey = tuple[str, int]


class InvalidInput(ValueError):
    """An input was supplied but is invalid or inconsistent."""


@dataclass
class Validation:
    scores: pd.DataFrame
    baselines: pd.DataFrame
    needle: pd.DataFrame
    manifest: dict[str, Any]

    def paired_scores(self, ablation: str) -> pd.DataFrame:
        """All ten checkpoints on the fixed matched cohort for this contrast."""
        benchmark = self.manifest["benchmark"]
        if self.manifest["mode"] == "final" and not benchmark["complete"]:
            raise InvalidInput("final benchmark coverage is incomplete")
        seeds = benchmark["matched_seeds"][ablation]
        return self.scores[
            self.scores["model"].isin(("full", ablation))
            & self.scores["seed"].isin(seeds)
        ].copy()


def file_record(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        return {
            "path": str(path.resolve()),
            "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
        }


def csv_paths(inputs: list[Path], *, scoring: bool = False) -> list[Path]:
    """Accept individual files, or directories including the shared flat layout."""
    paths = []
    for path in inputs:
        if path.is_file():
            paths.append(path)
        elif path.is_dir():
            for child in sorted(path.rglob("*.csv" if not scoring else "*.csv*")):
                if not child.is_file():
                    continue
                if scoring:
                    if child.name in {f"{m}.csv" for m in BASELINES}:
                        continue
                    if not child.name.endswith((".csv", ".csv.partial")):
                        continue
                elif SCORE_NAME.fullmatch(child.name):
                    continue
                paths.append(child)
        else:
            raise InvalidInput(f"{path}: input path does not exist")
    seen = set()
    for path in paths:
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity in seen:
            raise InvalidInput(f"{path}: duplicate artifact path")
        seen.add(identity)
    return paths


def csv_header(path: Path, columns: tuple[str, ...], optional=()) -> set[str]:
    """Check structure before pandas can pad fields or mangle duplicate headers."""
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, [])
            names = set(header)
            if (
                len(names) != len(header)
                or names - set(columns)
                or set(columns) - names - set(optional)
            ):
                raise InvalidInput(f"{path}: unexpected CSV header: {header}")
            for row in reader:
                if row and len(row) != len(header):
                    raise InvalidInput(
                        f"{path}:{reader.line_num}: malformed CSV record"
                    )
    except (csv.Error, UnicodeError) as error:
        raise InvalidInput(f"{path}: malformed CSV: {error}") from error
    return names


def result_frame(path: Path, *, baseline: bool = False) -> pd.DataFrame:
    header = csv_header(path, COLUMNS, ("seed", "checkpoint_step") if baseline else ())
    try:
        if baseline and "checkpoint_step" not in header:
            # The shared loader already supports an absent seed. Also allow an
            # old reference file with no checkpoint column.
            frame = pd.read_csv(path, dtype=DTYPES)
            return frame.reindex(columns=list(COLUMNS))
        return load_results(escape(str(path)))
    except ValueError as error:
        raise InvalidInput(f"{path}: {error}") from error


def score_identity(path: Path, seeds: tuple[int, ...]) -> tuple[str, int, int]:
    match = SCORE_NAME.fullmatch(path.name.removesuffix(".partial"))
    if not match:
        raise InvalidInput(f"{path}: expected <method>_seed<seed>_step<step>.csv")
    method, seed_text, step_text = match.groups()
    seed, step = int(seed_text), int(step_text)
    if method not in METHODS or seed not in seeds or step not in STEPS:
        raise InvalidInput(f"{path}: unexpected method, seed or checkpoint step")
    # Flat paths are valid. Check redundant identity when using run directories.
    if path.parent.name.startswith("seed_"):
        if path.parent.name != f"seed_{seed}":
            raise InvalidInput(f"{path}: seed directory disagrees with filename")
        if path.parent.parent.name != method:
            raise InvalidInput(f"{path}: method directory disagrees with filename")
    elif path.parent.name in METHODS and path.parent.name != method:
        raise InvalidInput(f"{path}: method directory disagrees with filename")
    return method, seed, step


def check_result(
    path: Path,
    frame: pd.DataFrame,
    method: str,
    expected: set[TableKey],
    metadata: dict[TableKey, tuple],
) -> set[TableKey]:
    if not frame["model"].eq(method).all() or not frame["source"].eq(SOURCE).all():
        raise InvalidInput(f"{path}: unexpected model or source")
    if not frame["status"].eq("ok").all() or not frame["error"].isna().all():
        raise InvalidInput(f"{path}: expected successful rows with no error")
    if frame["git_commit"].nunique(dropna=False) > 1:
        raise InvalidInput(f"{path}: inconsistent evaluator commits within file")

    for column in (*METRICS, "time_s"):
        upper = 1 if column not in ("log_loss", "time_s") else math.inf
        values = frame[column]
        if not (values.map(math.isfinite) & values.between(0, upper)).all():
            raise InvalidInput(f"{path}: missing or invalid {column}")

    keys = set()
    for row in frame.to_dict("records"):
        key = (str(row["table_id"]), int(row["split_seed"]))
        if key not in expected:
            raise InvalidInput(f"{path}: unexpected dataset or split {key}")
        if key in keys:
            raise InvalidInput(f"{path}: duplicate or conflicting evaluation key {key}")
        keys.add(key)
        n_train, n_test, n_features, n_classes, version = (
            row[column] for column in TABLE_METADATA
        )
        if not (
            2 <= n_train <= 2048
            and n_test > 0
            and n_features > 0
            and 2 <= n_classes <= min(10, n_train)
        ):
            raise InvalidInput(f"{path}: invalid table dimensions for {key}")
        values = (
            n_train,
            n_test,
            n_features,
            n_classes,
            None if pd.isna(version) else version,
        )
        if metadata.setdefault(key, values) != values:
            raise InvalidInput(f"{path}: inconsistent table metadata for {key}")
    return keys


def evaluator_commit(frame: pd.DataFrame) -> str | None:
    if frame.empty:
        return None
    commit = frame["git_commit"].iat[0]
    return None if pd.isna(commit) or commit == "unknown" else str(commit)


def combine(frames: list[pd.DataFrame], columns) -> pd.DataFrame:
    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=list(columns))
    )


def read_benchmark(scoring, baselines, seeds):
    expected = set(product(map(str, TABPFN_VAL_DATASETS.values()), SPLITS))
    metadata: dict[TableKey, tuple] = {}
    scores, references = [], []
    score_files, baseline_files = {}, {}
    paths = csv_paths(scoring, scoring=True)
    finished = {path.resolve() for path in paths if path.suffix == ".csv"}
    for path in paths:
        # A leftover .partial next to its finished CSV is from an earlier attempt.
        if path.suffix == ".partial" and path.with_suffix("").resolve() in finished:
            continue
        identity = score_identity(path, seeds)
        method, seed, step = identity
        if identity in score_files:
            raise InvalidInput(f"{path}: duplicate checkpoint artifact {identity}")
        record = file_record(path)
        score_files[identity] = record
        if path.name.endswith(".csv.partial"):
            record.update(status="partial", rows=0)
            continue
        frame = result_frame(path)
        if (
            not frame["seed"].eq(seed).all()
            or not frame["checkpoint_step"].eq(step).all()
        ):
            raise InvalidInput(f"{path}: row seed or step disagrees with filename")
        keys = check_result(path, frame, method, expected, metadata)
        record.update(
            status="complete" if keys == expected else "incomplete",
            rows=len(frame),
            missing_keys=sorted(expected - keys),
            evaluator_commit=evaluator_commit(frame),
        )
        scores.append(frame)

    baseline_keys = {}
    for path in csv_paths(baselines):
        method = path.stem
        if path.suffix != ".csv" or method not in BASELINES:
            raise InvalidInput(f"{path}: unexpected baseline filename")
        if method in baseline_files:
            raise InvalidInput(f"{path}: duplicate baseline artifact {method}")
        frame = result_frame(path, baseline=True)
        if not frame["seed"].isna().all() or not frame["checkpoint_step"].isna().all():
            raise InvalidInput(f"{path}: baseline has a pretraining seed or checkpoint")
        keys = check_result(path, frame, method, expected, metadata)
        baseline_keys[method] = keys
        baseline_files[method] = file_record(path) | {
            "rows": len(frame),
            "missing_keys": sorted(expected - keys),
            "evaluator_commit": evaluator_commit(frame),
        }
        references.append(frame)

    runs = []
    complete_runs = set()
    for method, seed in product(METHODS, seeds):
        steps = {
            step: score_files.get((method, seed, step), {"status": "missing"})
            for step in STEPS
        }
        statuses = {record["status"] for record in steps.values()}
        status = "complete" if statuses == {"complete"} else "incomplete"
        if statuses == {"missing"}:
            status = "missing"
        if status == "complete":
            complete_runs.add((method, seed))
        runs.append(
            {"method": method, "seed": seed, "status": status, "checkpoints": steps}
        )

    missing_baselines = sorted(set(BASELINES) - baseline_files.keys())
    common_baseline_keys = (
        set.intersection(*baseline_keys.values()) if not missing_baselines else set()
    )
    coverage = {
        "complete": len(complete_runs) == len(runs)
        and common_baseline_keys == expected,
        "scoring_csvs": sum(r["status"] != "partial" for r in score_files.values()),
        "evaluation_rows": sum(r["rows"] for r in score_files.values()),
        "expected_keys_per_checkpoint": len(expected),
        "runs": runs,
        "matched_seeds": {
            ablation: [
                seed
                for seed in seeds
                if {("full", seed), (ablation, seed)} <= complete_runs
            ]
            for ablation in COMPARISONS
        },
        "baseline_files": baseline_files,
        "missing_baselines": missing_baselines,
        "common_baseline_keys": sorted(common_baseline_keys),
    }
    return combine(scores, COLUMNS), combine(references, COLUMNS), coverage


def read_needle(inputs: list[Path], seeds: tuple[int, ...]):
    expected = set(product(NEEDLE_METHODS, seeds, (FINAL_STEP,), (0,), SIZES))
    files, frames, seen = [], [], set()
    for path in csv_paths(inputs):
        csv_header(path, tuple(NEEDLE_COLUMNS))
        try:
            frame = pd.read_csv(
                path, dtype={column: "int64" for column in (*NEEDLE_KEY[1:], "n_train")}
            )
        except ValueError as error:
            raise InvalidInput(f"{path}: {error}") from error
        for row in frame.to_dict("records"):
            key = tuple(row[column] for column in NEEDLE_KEY)
            if key not in expected:
                raise InvalidInput(f"{path}: unexpected needle key {key}")
            if key in seen:
                raise InvalidInput(f"{path}: duplicate or conflicting needle key {key}")
            seen.add(key)
            if row["n_train"] != row["n_negative"] + 1:
                raise InvalidInput(f"{path}: invalid needle n_train for {key}")
            for column in ("accuracy", "attention_entropy"):
                value = row[column]
                # float32 entropy over near-uniform attention can end just above 1.
                top = 1 + 1e-6 if column == "attention_entropy" else 1
                if not isinstance(value, (int, float)) or not 0 <= value <= top:
                    raise InvalidInput(f"{path}: invalid needle {column} for {key}")
            correct = row["accuracy"] * N_TEST
            if not math.isclose(correct, round(correct), abs_tol=1e-9, rel_tol=0):
                raise InvalidInput(
                    f"{path}: needle accuracy disagrees with {N_TEST} test rows"
                )
        files.append(file_record(path) | {"rows": len(frame)})
        frames.append(frame)
    missing = expected - seen
    coverage = {
        "status": "complete" if not missing else "incomplete" if seen else "absent",
        "complete": not missing,
        "files": files,
        "rows": len(seen),
        "expected_rows": len(expected),
        "missing_keys": sorted(missing),
        "matched_seeds": [
            seed for seed in seeds if all(key[1] != seed for key in missing)
        ],
    }
    return combine(frames, NEEDLE_COLUMNS), coverage, seen


def training_evidence(root: Path | None, method: str, seed: int, steps: set[int]):
    record: dict[str, Any] = {"method": method, "seed": seed}
    missing = []
    if root is None or not (run := root / method / f"seed_{seed}").is_dir():
        return record | {"missing_evidence": ["training_bundle"]}
    if (path := run / "run.json").is_file():
        try:
            info = json.loads(path.read_text())
        except ValueError as error:
            raise InvalidInput(f"{path}: invalid training metadata") from error
        if not isinstance(info, dict) or info.get("seed") not in (None, seed):
            raise InvalidInput(f"{path}: invalid training run identity")
        last_step = info.get("step")
        if last_step is not None and (
            type(last_step) is not int or last_step < max(steps)
        ):
            raise InvalidInput(
                f"{path}: training progress contradicts a scored checkpoint"
            )
        record["run"] = file_record(path) | {"metadata": info}
        missing.extend(
            f"run.json:{field}"
            for field in ("commit", "seed", "num_workers", "status", "step")
            if info.get(field) is None
        )
        job = str(info.get("slurm_job_id", ""))
        submission = run / f"{job}_submission.sh" if job.isdecimal() else None
        if submission is not None and submission.is_file():
            images = sorted(
                set(re.findall(r"oras://[^\s'\"]+", submission.read_text()))
            )
            record["submission"] = file_record(submission) | {
                "image_references": images
            }
            if not images:
                missing.append("training_image_reference")
        else:
            missing.append("training_submission")
    else:
        missing.append("run.json")
    if (path := run / ".hydra" / "config.yaml").is_file():
        try:
            config = load_from_yaml(path)
            identity = (method_name(config.model), config.cfg.seed)
        except Exception as error:
            raise InvalidInput(f"{path}: cannot read training configuration") from error
        if identity != (method, seed):
            raise InvalidInput(
                f"{path}: training configuration disagrees with run identity"
            )
        record["config"] = file_record(path)
    else:
        missing.append(".hydra/config.yaml")

    checkpoints = {}
    for step in sorted(steps):
        path = run / f"step_{step}.pt"
        if not path.is_file():
            missing.append(path.name)
            continue
        try:
            # Memory-map the tensors and inspect only the stored metadata.
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except Exception as error:
            raise InvalidInput(f"{path}: cannot read checkpoint metadata") from error
        if (
            not isinstance(state, dict)
            or state.get("step") != step
            or "model" not in state
        ):
            raise InvalidInput(f"{path}: invalid checkpoint or mismatched stored step")
        stored_seed = state.get("seed")
        if stored_seed is None:
            missing.append(f"{path.name}:seed")
        elif stored_seed != seed:
            raise InvalidInput(f"{path}: checkpoint seed disagrees with run identity")
        checkpoints[step] = file_record(path) | {
            "step": step,
            "stored_seed": stored_seed,
        }
    return record | {"checkpoints": checkpoints, "missing_evidence": missing}


def validate(
    scoring: list[Path],
    baselines: list[Path],
    needle: list[Path],
    *,
    seeds: tuple[int, ...] = SEEDS,
    training: Path | None = None,
    mode: str = "exploratory",
    experiment: str = "both",
) -> Validation:
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise InvalidInput("expected a nonempty cohort of distinct nonnegative seeds")
    if training is not None and not training.is_dir():
        raise InvalidInput(f"{training}: training root is not a directory")
    scores, references, benchmark = read_benchmark(scoring, baselines, seeds)
    needle_frame, needle_coverage, needle_keys = read_needle(needle, seeds)
    required = ("benchmark", "needle") if experiment == "both" else (experiment,)
    coverage = {"benchmark": benchmark, "needle": needle_coverage}

    training_steps: dict[tuple[str, int], set[int]] = {}
    for run in benchmark["runs"]:
        steps = {
            step
            for step, entry in run["checkpoints"].items()
            if entry["status"] in {"complete", "incomplete"}
        }
        if steps:
            training_steps[run["method"], run["seed"]] = steps
    for method, seed, step, _, _ in needle_keys:
        training_steps.setdefault((method, seed), set()).add(step)
    manifest = {
        "mode": mode,
        "requested_experiment": experiment,
        "required_coverage_complete": all(
            coverage[name]["complete"] for name in required
        ),
        "expected_seeds": seeds,
        "expected_steps": STEPS,
        **coverage,
        "training": [
            training_evidence(training, method, seed, steps)
            for (method, seed), steps in sorted(training_steps.items())
        ],
        "unverified": [
            *(
                ["seed 42 pilot eligibility requires team confirmation"]
                if 42 in seeds
                else []
            ),
            "scoring invocation, image digest and OpenML row identity are not in the CSVs",
            "needle evaluator commit and checkpoint linkage are not in the needle CSVs",
        ],
    }
    return Validation(scores, references, needle_frame, manifest)


def coverage_report(manifest: dict[str, Any]) -> str:
    benchmark, needle = manifest["benchmark"], manifest["needle"]
    runs = benchmark["runs"]
    counts = {
        s: sum(r["status"] == s for r in runs)
        for s in ("complete", "incomplete", "missing")
    }
    checkpoint_counts = {
        status: sum(
            entry["status"] == status
            for run in runs
            for entry in run["checkpoints"].values()
        )
        for status in ("missing", "partial", "incomplete")
    }

    def labels(values):
        return ", ".join(map(str, values)) or "none"

    verdict = "COMPLETE" if manifest["required_coverage_complete"] else "INCOMPLETE"
    lines = [
        f"MS2 {manifest['mode'].upper()} — {manifest['requested_experiment']} {verdict}",
        f"Expected seeds: {labels(manifest['expected_seeds'])}",
        f"Benchmark: {benchmark['scoring_csvs']} scoring CSVs, "
        f"{benchmark['evaluation_rows']} valid evaluation rows",
        "Scored runs: " + ", ".join(f"{n} {s}" for s, n in counts.items()),
        "Checkpoints: " + ", ".join(f"{n} {s}" for s, n in checkpoint_counts.items()),
        *(
            f"Matched full vs {method}: {labels(seeds)}"
            for method, seeds in benchmark["matched_seeds"].items()
        ),
        f"Corrected baselines: {labels(benchmark['baseline_files'])}; "
        f"{len(benchmark['common_baseline_keys'])} common evaluation keys",
        f"Needle: {needle['status']}, {needle['rows']}/{needle['expected_rows']} rows",
        "Coverage is separate from provenance. See provenance.json for gaps and evidence.",
    ]
    return "\n".join(lines) + "\n"


def input_parser(description: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--scoring", type=Path, nargs="+", default=[])
    parser.add_argument("--baselines", type=Path, nargs="+", default=[])
    parser.add_argument("--needle", type=Path, nargs="+", default=[])
    parser.add_argument("--training", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--mode", choices=("exploratory", "final"), required=True)
    parser.add_argument(
        "--experiment", choices=("benchmark", "needle", "both"), default="both"
    )
    parser.add_argument("--out", type=Path, required=True, help="new report directory")
    return parser


def validate_arguments(args: argparse.Namespace) -> tuple[Path, Validation]:
    out = args.out.resolve()
    inputs = [*args.scoring, *args.baselines, *args.needle]
    if args.training is not None:
        inputs.append(args.training)
    if any(path.is_dir() and out.is_relative_to(path.resolve()) for path in inputs):
        raise InvalidInput("output directory must be outside raw input directories")
    if out.exists():
        raise InvalidInput(f"{out}: report directory already exists")
    return out, validate(
        args.scoring,
        args.baselines,
        args.needle,
        seeds=tuple(args.seeds),
        training=args.training,
        mode=args.mode,
        experiment=args.experiment,
    )


def write_diagnostics(out: Path, result: Validation) -> str:
    report = coverage_report(result.manifest)
    provenance = json.dumps(result.manifest, indent=2, allow_nan=False)
    (out / "coverage.txt").write_text(report, encoding="utf-8")
    (out / "provenance.json").write_text(provenance + "\n", encoding="utf-8")
    return report


def main() -> int:
    args = input_parser(__doc__).parse_args()
    try:
        out, result = validate_arguments(args)
        out.mkdir(parents=True, exist_ok=False)
        report = write_diagnostics(out, result)
    except (ValueError, OSError) as error:
        print(f"MS2 validation error: {error}", file=sys.stderr)
        return 2
    print(report, end="")
    if args.mode == "final" and not result.manifest["required_coverage_complete"]:
        print(
            "Final deliverable refused because required coverage is incomplete.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
