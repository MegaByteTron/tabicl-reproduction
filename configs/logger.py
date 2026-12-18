"""Experiment tracking (group logger: wandb, none).

Metrics always go to <run dir>/metrics.csv; this adds W&B on top.
"""

from hydra_zen import builds
from lightning.pytorch.loggers import WandbLogger

# Extra keyword arguments of WandbLogger go to wandb.init, so mode works.
# Disabled by default: a run never talks to W&B unless WANDB_MODE=online.
# WANDB_ENTITY is read by wandb itself.
WandbConfig = builds(
    WandbLogger,
    zen_partial=True,
    project="${oc.env:WANDB_PROJECT,tabicl-reproduction}",
    mode="${oc.env:WANDB_MODE,disabled}",
    log_model=True,
)
