"""Registers all configs with Hydra; importing this module is enough.

Pick options with `group=name` (model=small, optimizer=muon) and change
single values with `key=value` (optimizer.lr=1e-3, experiment.max_steps=2000).
"""

from hydra.conf import HydraConf, RunDir
from hydra_zen import builds, store

from configs.data import PriorData
from configs.evaluator import TabPFNValEvaluator
from configs.experiment import ExperimentConfig, MS2Config
from configs.logger import WandbConfig
from configs.model import PaperModel, SmallModel, TinyModel
from configs.optimizer import AdamW, AdamWScheduleFree, Muon
from configs.scheduler import ConstantSchedule, WarmupCosine
from configs.trainer import TrainerConfig
from tabicl_reproduction.training.evaluate import evaluate
from tabicl_reproduction.training.train import train


def nothing() -> None:
    """Target of the "none" options: they instantiate to None, which train() and
    evaluate() read as "not wanted". A plain None cannot be a group option."""
    return None


NoComponent = builds(nothing)

store(ExperimentConfig, group="experiment", name="default")
store(MS2Config, group="experiment", name="ms2")

model_store = store(group="model")
model_store(PaperModel, name="paper")
model_store(SmallModel, name="small")
model_store(TinyModel, name="tiny")

optimizer_store = store(group="optimizer")
optimizer_store(AdamWScheduleFree, name="adamw_sf")
optimizer_store(AdamW, name="adamw")
optimizer_store(Muon, name="muon")

scheduler_store = store(group="scheduler")
scheduler_store(ConstantSchedule, name="constant")
scheduler_store(WarmupCosine, name="warmup_cosine")

store(PriorData, group="data", name="prior")

evaluator_store = store(group="evaluator")
evaluator_store(TabPFNValEvaluator, name="tabpfn_val")
evaluator_store(NoComponent, name="none")

store(TrainerConfig, group="trainer", name="default")

logger_store = store(group="logger")
logger_store(WandbConfig, name="wandb")
logger_store(NoComponent, name="none")

# One folder per run, also for local runs (Hydra's default would be outputs/<date>).
store(
    HydraConf(
        run=RunDir("outputs/runs/${now:%Y-%m-%d}/${now:%H-%M-%S-%f}"),
    ),
    name="config",
    group="hydra",
    package="hydra",
)


# scripts/train.py runs this root; populate_full_signature makes every
# argument of train() a config field. config is filled in by the script with
# the resolved config, so it is not a field.
store(
    builds(
        train,
        populate_full_signature=True,
        zen_exclude=["config"],
        hydra_defaults=[
            "_self_",
            {"experiment": "default"},
            {"model": "small"},
            {"optimizer": "adamw_sf"},
            {"scheduler": "constant"},
            {"data": "prior"},
            {"evaluator": "none"},
            {"trainer": "default"},
            {"logger": "wandb"},
        ],
    ),
    name="train",
)

# scripts/evaluate.py: reuses the model and evaluator groups, so `model=small`
# means the same in both. checkpoint is required (populated as ???).
store(
    builds(
        evaluate,
        populate_full_signature=True,
        run_dir="${hydra:runtime.output_dir}",
        hydra_defaults=[
            "_self_",
            {"model": "small"},
            {"evaluator": "tabpfn_val"},
        ],
    ),
    name="evaluate",
)
