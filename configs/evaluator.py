"""Benchmark evaluation (group evaluator: tabpfn_val, none)."""

from hydra_zen import builds

from tabicl_reproduction.data import load_data
from tabicl_reproduction.training.evaluator import Evaluator

TabPFNValEvaluator = builds(
    Evaluator,
    zen_partial=True,
    tables=builds(load_data, dataset="tabpfn_val"),
    max_classes="${model.max_classes}",
)
