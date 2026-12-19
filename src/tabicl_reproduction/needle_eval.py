"""Needle-in-a-haystack evaluation: accuracy and attention entropy per size.

From the repo root, with a run folder from training (it has .hydra/ and the
weights; see training/README.md):

    uv run python -m tabicl_reproduction.needle_eval <run dir> --sizes 512 --out results_test/needle.csv
    uv run python -m tabicl_reproduction.needle_eval <run dir>
    uv run python -m tabicl_reproduction.needle_eval <run dir> --weights step_2000 model --device cuda

The model is built from the run's saved config, so the variant (with or
without QASSMax) and the training seed come from the run. For every weights
file and needle size, one row is appended to results/needle.csv.
"""

import argparse
from pathlib import Path

import pandas as pd
from hydra_zen import instantiate

from tabicl_reproduction.data.needle import SIZES, NeedleDataset
from tabicl_reproduction.model.classifier import NanoTabICLv2Classifier
from tabicl_reproduction.model.entropy import attention_entropy
from tabicl_reproduction.model.model import NanoTabICLv2
from tabicl_reproduction.training.evaluate import (
    load_model,
    resolve_weights_path,
    run_info,
)

COLUMNS = [
    "method",
    "seed",
    "step",
    "n_negative",
    "n_train",
    "dataset_seed",
    "accuracy",
    "attention_entropy",
]


def evaluate(model: NanoTabICLv2, sizes=SIZES, dataset_seed: int = 0) -> list[dict]:
    """One row per needle size: accuracy on the 20 test rows and the entropy.

    Both come from one forward pass each, with the columns in their original
    order.
    """
    rows = []
    for table in NeedleDataset(sizes, dataset_seed):
        clf = NanoTabICLv2Classifier(model)
        clf.fit(table.X_train.numpy(), table.y_train.numpy())
        pred = clf.predict(table.X_test.numpy())
        rows.append(
            {
                "n_negative": table.dataset_id,
                "n_train": len(table.X_train),
                "dataset_seed": dataset_seed,
                "accuracy": float((pred == table.y_test.numpy()).mean()),
                "attention_entropy": attention_entropy(model, table),
            }
        )
    return rows


def method_and_seed(config, seed: int | None) -> tuple[str, int]:
    """The method name and training seed of a run, from its saved config."""
    # The needle experiment compares full and no_qassmax only.
    if not config.model.get("use_target_aware_embedding", True):
        raise ValueError("the run has no target-aware embedding; not a needle run")
    # Runs from before the switch have no use_qassmax key; they used QASSMax.
    method = "full" if config.model.get("use_qassmax", True) else "no_qassmax"
    if seed is None:
        raise ValueError("the run has no seed, so it can't be told apart from others")
    return method, seed


def load_run(run_dir: Path, device: str = "cpu") -> tuple[NanoTabICLv2, str, int]:
    """The model of a run (without weights), its method name and seed."""
    # The run saved its resolved config, so the model is built exactly as trained.
    info = run_info(run_dir)
    method, seed = method_and_seed(info.config, info.seed)
    return instantiate(info.config.model).to(device).eval(), method, seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a run on the needle task.")
    parser.add_argument("run_dir", type=Path, help="training run folder")
    parser.add_argument(
        "--weights", nargs="+", default=["model"], help="e.g. step_2000 model"
    )
    parser.add_argument("--out", type=Path, default=Path("results/needle.csv"))
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=SIZES, help="numbers of negatives"
    )
    parser.add_argument("--dataset-seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    model, method, seed = load_run(args.run_dir, args.device)
    for weights in args.weights:
        step = load_model(model, args.run_dir, weights)
        key = {"method": method, "seed": seed, "step": step}
        if args.out.exists():
            done = pd.read_csv(args.out)
            same = (
                (done["method"] == method)
                & (done["seed"] == seed)
                & (done["step"] == step)
                & (done["dataset_seed"] == args.dataset_seed)
            )
            if same.any():
                # The rows are appended, so a second run would add duplicates.
                raise SystemExit(f"{args.out} already has {key}; remove them first")
        print(
            f"Evaluating {method}, seed {seed}, step {step} ({resolve_weights_path(args.run_dir, weights).name})"
        )
        rows = [key | r for r in evaluate(model, args.sizes, args.dataset_seed)]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=COLUMNS).to_csv(
            args.out, mode="a", header=not args.out.exists(), index=False
        )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
