"""Dataset- and seed-level summaries for validated MS2 experiment panels."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from ms2_analysis import COMPARISONS, FINAL_STEP, Validation
from scipy.stats import PermutationMethod, wilcoxon

from tabicl_reproduction.baselines import BASELINES
from tabicl_reproduction.data.benchmarks import TABPFN_VAL_DATASETS
from tabicl_reproduction.data.needle import N_TEST

RAW_METRICS = ("log_loss", "roc_auc")
NORMALIZED = "normalized_log_loss"
NORMALIZATION = "corrected-baseline-minmax"
NEEDLE_METRICS = ("accuracy", "attention_entropy")
DIFFERENCE_DECIMALS = 12
DATASET_NAMES = {str(dataset): name for name, dataset in TABPFN_VAL_DATASETS.items()}


@dataclass
class Benchmark:
    tables: dict[str, pd.DataFrame]
    cohorts: dict[str, list[int]]
    normalization: str


def split_means(rows: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Average two scorable splits, retaining one observation per dataset."""
    if not np.isfinite(rows[list(RAW_METRICS)].to_numpy(dtype=float)).all():
        raise ValueError("benchmark metrics must be defined and finite on both splits")
    groups = rows.groupby(keys + ["table_id"], sort=True)
    if not (
        groups["split_seed"].size().eq(2).all()
        and groups["split_seed"]
        .agg(frozenset)
        .map(lambda splits: splits == {0, 1})
        .all()
    ):
        raise ValueError("expected splits 0 and 1 for every dataset")
    return groups[list(RAW_METRICS)].mean().reset_index()


def baseline_ranges(references: pd.DataFrame, dataset_ids: pd.Index) -> pd.DataFrame:
    """Fit the exploratory anchors on split-averaged corrected baselines only."""
    losses = references.pivot(index="table_id", columns="model", values="log_loss")
    losses = losses.reindex(index=dataset_ids, columns=list(BASELINES))
    low, high = losses.min(axis=1, skipna=False), losses.max(axis=1, skipna=False)
    span = high - low
    return (
        pd.DataFrame(
            {
                "minimum": low,
                "maximum": high,
                "range": span,
                "status": np.select(
                    [span.isna(), span.eq(0)],
                    ["missing_reference", "zero_range"],
                    "eligible",
                ),
            }
        )
        .rename_axis("table_id")
        .reset_index()
    )


def metric_rows(rows: pd.DataFrame, keys: list[str], anchors: pd.DataFrame | None):
    """Use exactly the same per-dataset transform for models and references."""
    metrics = list(RAW_METRICS)
    if anchors is not None:
        rows = rows.merge(
            anchors[["table_id", "minimum", "range"]],
            on="table_id",
            validate="many_to_one",
        )
        rows = rows.assign(
            normalized_log_loss=(rows["log_loss"] - rows["minimum"])
            / rows["range"].where(rows["range"] > 0)
        )
        metrics.append(NORMALIZED)
    return rows.melt(id_vars=keys + ["table_id"], value_vars=metrics, var_name="metric")


def summarize(
    rows: pd.DataFrame, keys: list[str], value: str = "value"
) -> pd.DataFrame:
    return (
        rows.groupby(keys, sort=True)[value]
        .agg(mean="mean", sd="std", n_seeds="count")
        .reset_index()
    )


def signed_direction(values):
    return np.sign(values.round(DIFFERENCE_DECIMALS))


def add_direction(summary: pd.DataFrame) -> pd.DataFrame:
    return summary.assign(
        sign_reversal=summary["wins"].gt(0) & summary["losses"].gt(0),
        all_seeds_same_direction=(
            summary["wins"].eq(summary["n_seeds"])
            | summary["losses"].eq(summary["n_seeds"])
            | summary["ties"].eq(summary["n_seeds"])
        ),
    )


def effect_rows(dataset_scores: pd.DataFrame, ablation: str) -> pd.DataFrame:
    scores = dataset_scores[dataset_scores["checkpoint_step"].eq(FINAL_STEP)]
    wide = scores.pivot(
        index=["seed", "table_id"], columns="model", values=list(RAW_METRICS)
    )
    if wide.empty or wide.isna().any().any():
        raise ValueError(f"{ablation}: missing paired scores at step {FINAL_STEP}")
    effects = pd.DataFrame(
        {
            "log_loss": wide["log_loss"][ablation] - wide["log_loss"]["full"],
            "roc_auc": wide["roc_auc"]["full"] - wide["roc_auc"][ablation],
        }
    ).reset_index()
    effects = effects.melt(
        id_vars=["seed", "table_id"], var_name="metric", value_name="effect"
    )
    return effects.assign(
        dataset=effects["table_id"].map(DATASET_NAMES).fillna(effects["table_id"])
    )


def summarize_effects(effects: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    sign = signed_direction(effects["effect"])
    return (
        effects.assign(win=sign > 0, tie=sign == 0, loss=sign < 0)
        .groupby(keys, sort=True)
        .agg(
            mean_effect=("effect", "mean"),
            sd_effect=("effect", "std"),
            wins=("win", "sum"),
            ties=("tie", "sum"),
            losses=("loss", "sum"),
        )
        .reset_index()
    )


def wilcoxon_result(values: pd.Series, n_seeds: int, mode: str) -> dict:
    """Conditional paired test with one seed-averaged difference per dataset."""
    differences = values.to_numpy(dtype=float).round(DIFFERENCE_DECIMALS)
    nonzero = int(np.count_nonzero(differences))
    if not len(differences) or not np.isfinite(differences).all():
        raise ValueError("Wilcoxon requires finite dataset differences")
    if nonzero:
        result = wilcoxon(
            differences,
            zero_method="wilcox",
            alternative="two-sided",
            method=PermutationMethod(
                n_resamples=99_999, batch=2048, rng=np.random.default_rng(42)
            ),
        )
        statistic, p_value = float(result.statistic), float(result.pvalue)
    else:
        statistic, p_value = 0.0, 1.0
    return {
        "statistic": statistic,
        "p_value": p_value,
        "n_datasets": len(differences),
        "n_nonzero": nonzero,
        "median_effect": float(np.median(differences)),
        "n_seeds": n_seeds,
        "test_status": "permutation" if nonzero else "all_zero",
        "inference_scope": "final_conditional"
        if mode == "final" and n_seeds > 1
        else "exploratory_conditional",
    }


def benchmark_summaries(result: Validation, *, normalize: bool) -> Benchmark:
    mode = result.manifest["mode"]
    cohorts = result.manifest["benchmark"]["matched_seeds"]
    normalization = (
        ("approved" if mode == "final" else "provisional") if normalize else "disabled"
    )
    baseline_rows = result.baselines
    complete_splits = (
        baseline_rows.groupby(["model", "table_id"])["split_seed"]
        .transform("size")
        .eq(2)
    )
    references = split_means(baseline_rows[complete_splits], ["model"])
    expected_ids = pd.Index(
        sorted(
            {str(i) for i in TABPFN_VAL_DATASETS.values()} | set(references["table_id"])
        )
    )
    # The validated cohort has the exact registry. Include its keys even if
    # every baseline file is missing.
    expected_ids = expected_ids.union(pd.Index(result.scores["table_id"].unique()))
    anchors = baseline_ranges(references, expected_ids) if normalize else None
    tables: dict[str, list[pd.DataFrame]] = {}
    if anchors is not None:
        tables["normalization_ranges"] = [
            anchors.assign(
                mode=mode, normalization=normalization, definition=NORMALIZATION
            )
        ]

    def add(name: str, frame: pd.DataFrame, context: dict) -> None:
        frame = frame.assign(**context)
        if "metric" in frame.columns:
            frame["normalization"] = frame["normalization"].where(
                frame["metric"].eq(NORMALIZED), "not_applied"
            )
        tables.setdefault(name, []).append(frame)

    for ablation, seeds in cohorts.items():
        if not seeds:
            continue
        context = {
            "comparison": ablation,
            "analysis_role": "primary" if ablation == COMPARISONS[0] else "secondary",
            "cohort": ",".join(map(str, seeds)),
            "mode": mode,
            "normalization": normalization,
        }
        paired = result.paired_scores(ablation).astype(
            {"seed": "int64", "checkpoint_step": "int64"}
        )
        dataset_scores = split_means(paired, ["model", "seed", "checkpoint_step"])
        run_values = metric_rows(
            dataset_scores, ["model", "seed", "checkpoint_step"], anchors
        )
        run = (
            run_values.groupby(
                ["model", "seed", "checkpoint_step", "metric"], sort=True
            )["value"]
            .agg(value="mean", n_datasets="count")
            .reset_index()
        )
        add("run_metrics", run, context)
        curves = summarize(run, ["model", "checkpoint_step", "metric"]).merge(
            run.groupby("metric")["n_datasets"].min().rename("n_datasets"), on="metric"
        )
        add("learning_curves", curves, context)
        final = curves[curves["checkpoint_step"].eq(FINAL_STEP)]

        expected_counts = dict(zip(curves["metric"], curves["n_datasets"], strict=True))
        baseline = metric_rows(references, ["model"], anchors)
        baseline = (
            baseline.groupby(["model", "metric"], sort=True)["value"]
            .agg(mean="mean", n_datasets="count")
            .reset_index()
        )
        baseline = baseline[
            baseline["n_datasets"].gt(0)
            & baseline["n_datasets"].eq(baseline["metric"].map(expected_counts))
        ].assign(sd=np.nan, n_seeds=0)
        add("baseline_references", baseline, context)
        add(
            "final_checkpoint",
            pd.concat(
                [
                    final.assign(row_type="pretrained"),
                    baseline.assign(row_type="classical_reference"),
                ],
                ignore_index=True,
            )
            .astype({"checkpoint_step": "Int64"})
            .assign(comparison_step=FINAL_STEP),
            context,
        )

        effects = effect_rows(dataset_scores, ablation).assign(
            checkpoint_step=FINAL_STEP
        )
        add("dataset_seed_effects", effects, context)
        per_dataset = summarize_effects(effects, ["metric", "table_id", "dataset"])
        per_dataset = add_direction(
            per_dataset.assign(n_seeds=len(seeds), checkpoint_step=FINAL_STEP)
        )
        add("dataset_effects", per_dataset, context)
        logloss = per_dataset[per_dataset["metric"].eq("log_loss")]
        direction = signed_direction(logloss["mean_effect"])
        add(
            "log_loss_examples",
            pd.concat(
                [
                    logloss[direction > 0]
                    .nlargest(3, "mean_effect")
                    .assign(favors="full"),
                    logloss[direction < 0]
                    .nsmallest(3, "mean_effect")
                    .assign(favors=ablation),
                ],
                ignore_index=True,
            ),
            context,
        )

        seed = summarize_effects(effects, ["seed", "metric"]).drop(columns="sd_effect")
        count = seed["wins"] + seed["ties"] + seed["losses"]
        seed = seed.assign(
            n_datasets=count, win_rate=seed["wins"] / count, checkpoint_step=FINAL_STEP
        )
        add("seed_effects", seed, context)
        spread = summarize_effects(
            seed.rename(columns={"mean_effect": "effect"}), ["metric"]
        )
        rates = summarize(seed, ["metric"], "win_rate").rename(
            columns={"mean": "mean_win_rate", "sd": "sd_win_rate"}
        )
        add(
            "seed_effect_summary",
            add_direction(spread.merge(rates, on="metric")).assign(
                n_datasets=count.iloc[0], checkpoint_step=FINAL_STEP
            ),
            context,
        )

        if ablation == COMPARISONS[0]:
            add(
                "wilcoxon",
                pd.DataFrame(
                    [wilcoxon_result(logloss["mean_effect"], len(seeds), mode)]
                ).assign(metric="log_loss", checkpoint_step=FINAL_STEP),
                context,
            )

    return Benchmark(
        {name: pd.concat(frames, ignore_index=True) for name, frames in tables.items()},
        cohorts,
        normalization,
    )


def needle_summaries(result: Validation) -> dict[str, pd.DataFrame]:
    seeds = result.manifest["needle"]["matched_seeds"]
    if not seeds:
        return {}
    rows = result.needle[result.needle["seed"].isin(seeds)]
    keys = ["step", "dataset_seed", "n_negative", "n_train"]
    runs = rows.melt(
        id_vars=[*keys, "method", "seed"],
        value_vars=list(NEEDLE_METRICS),
        var_name="metric",
    )
    summary = summarize(runs, [*keys, "method", "metric"])
    paired = runs.pivot(
        index=[*keys, "seed", "metric"], columns="method", values="value"
    )
    paired = (paired["full"] - paired["no_qassmax"]).rename("effect").reset_index()
    effects = summarize(paired, [*keys, "metric"], "effect")
    mode = result.manifest["mode"]
    return {
        name: frame.assign(mode=mode, cohort=",".join(map(str, seeds)), n_test=N_TEST)
        for name, frame in {
            "needle_runs": runs,
            "needle_summary": summary,
            "needle_seed_effects": paired,
            "needle_effect_summary": effects,
        }.items()
    }
