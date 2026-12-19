"""Score a trained model on the same tables as the baselines.

From the repo root, with a run folder from training (it has .hydra/ and the
weights, e.g. checkpoints/step_1000.ckpt from experiment=ms2; see
training/README.md):

    uv run python -m tabicl_reproduction.score <run dir> --limit 5   # quick test
    uv run python -m tabicl_reproduction.score <run dir>             # last weights
    uv run python -m tabicl_reproduction.score <run dir> --weights step_1000 step_2000

Scores tabpfn_val (add --source all for the saved prior tables too). Writes
one file per step, results/ms2_tabpfn/<method>_seed<seed>_step<step>.csv,
next to the baselines, then prints the summary of all models and saves
results/ms2_tabpfn/summary.txt.
"""

import argparse
import time
from pathlib import Path

import torch
from hydra_zen import instantiate
from torch import nn

from tabicl_reproduction.baselines import result_tables, write_summary
from tabicl_reproduction.data import TableSample
from tabicl_reproduction.results import ResultsWriter, make_table_id
from tabicl_reproduction.training.evaluate import (
    load_model,
    resolve_weights_path,
    run_info,
    saved_seed,
    saved_step,
)

N_ORDERS = 8  # the official TabICL code also averages 8 predictions
# Model switch -> method name of the run when the switch is off.
ABLATIONS = {
    "use_target_aware_embedding": "no_target_embedding",
    "use_qassmax": "no_qassmax",
}


def method_name(model_config) -> str:
    """The method a run trained: full, or the switches it turned off."""
    off = [name for key, name in ABLATIONS.items() if not model_config.get(key, True)]
    return "+".join(off) or "full"


@torch.no_grad()
def predict_proba(
    model: nn.Module, table: TableSample, n_orders: int = N_ORDERS, seed: int = 0
) -> torch.Tensor:
    """Class probabilities for the test rows, averaged over column orders.

    The model depends on the order of the columns, so we predict with several
    random orders and average the probabilities. (The official TabICL code
    also shuffles columns over 8 predictions, plus other changes we leave out.)
    The first order is the original one, so n_orders=1 is a plain forward pass.
    """
    n_classes = int(table.y_train.max()) + 1
    X = torch.cat([table.X_train, table.X_test])
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(seed)
    n_features = X.shape[1]
    orders = [torch.arange(n_features)]
    orders += [
        torch.randperm(n_features, generator=generator) for _ in range(n_orders - 1)
    ]

    proba = torch.zeros(len(table.X_test), n_classes)
    for order in orders:  # one at a time: a batch of 8 big tables needs a lot of memory
        x = X[:, order].unsqueeze(0).to(device)
        logits = model(x, table.y_train.unsqueeze(0).to(device))[0, :, :n_classes]
        proba += torch.softmax(logits.float(), dim=-1).cpu()
    return proba / len(orders)


def score(
    model: nn.Module,
    out_csv: Path,
    *,
    name: str,
    step: int,
    seed: int | None,
    max_classes: int,
    source: str = "tabpfn_val",
    limit: int | None = None,
    n_orders: int = N_ORDERS,
) -> None:
    """Score the model on every result table and write out_csv."""
    writer = ResultsWriter(out_csv, model=name, checkpoint_step=step, seed=seed)
    for info, tables in result_tables(limit, source=source):
        for table in tables:
            table_id = make_table_id(info["source"], table.dataset_id)
            n_classes = int(table.y_train.max()) + 1
            # One class gives a meaningless "perfect" score (the baselines skip
            # it too); more than max_classes can't be predicted.
            if not 2 <= n_classes <= max_classes:
                reason = f"{n_classes} classes, the model needs 2 to {max_classes}"
                writer.skip(table, reason, table_id=table_id, **info)
                continue
            start = time.perf_counter()
            proba = predict_proba(model, table, n_orders)
            time_s = time.perf_counter() - start
            writer.add(table, proba, table_id=table_id, time_s=time_s, **info)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a trained model.")
    parser.add_argument("run_dir", type=Path, help="training run folder")
    parser.add_argument(
        "--weights", nargs="+", default=["model"], help="e.g. step_1000 model best"
    )
    parser.add_argument("--source", choices=("tabpfn_val", "all"), default="tabpfn_val")
    parser.add_argument("--limit", type=int, help="tables per source, quick test")
    parser.add_argument(
        "--out",
        type=Path,
        help="default: results/ms2_tabpfn/ (results_test/ with --limit)",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    out = args.out or Path("results_test" if args.limit else "results/ms2_tabpfn")

    # The run saved its resolved config, so the model is built exactly as trained.
    info = run_info(args.run_dir)
    config, seed = info.config, info.seed
    method = method_name(config.model)
    if seed is None:
        raise SystemExit(f"{args.run_dir} has no seed")
    # Check everything first, so a mistake can't stop the scoring halfway.
    steps = []
    for weights in args.weights:
        path = resolve_weights_path(args.run_dir, weights)
        if not path.exists():
            raise SystemExit(f"{path} does not exist")
        # Weights that record their training seed must match the run's config.
        trained_seed = saved_seed(args.run_dir, weights)
        if trained_seed is not None and trained_seed != seed:
            raise SystemExit(f"{path} was trained with seed {trained_seed}, not {seed}")
        steps.append(saved_step(args.run_dir, weights))
    # Named by step: model.pt and the last step checkpoint are the same weights.
    out_csvs = [out / f"{method}_seed{seed}_step{step}.csv" for step in steps]
    if len(set(out_csvs)) < len(out_csvs):
        raise SystemExit(f"Two of {args.weights} are from the same step")
    for out_csv in out_csvs:
        if out_csv.exists():
            # The writer appends, so a second run would add duplicate rows.
            raise SystemExit(f"{out_csv} already exists; move or delete it first")

    model = instantiate(config.model)
    for weights, out_csv in zip(args.weights, out_csvs, strict=True):
        step = load_model(model, args.run_dir, weights)
        model.to(args.device).eval()
        print(f"Scoring {resolve_weights_path(args.run_dir, weights)} (step {step})")
        # Renamed to .csv only when complete, so an interrupted scoring
        # never looks finished (the summary reads *.csv).
        partial = out_csv.with_name(out_csv.name + ".partial")
        partial.unlink(missing_ok=True)
        score(
            model,
            partial,
            name=method,
            step=step,
            seed=seed,
            max_classes=config.model.max_classes,
            source=args.source,
            limit=args.limit,
        )
        partial.replace(out_csv)
    write_summary(out)


if __name__ == "__main__":
    main()
