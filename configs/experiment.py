"""Run settings that are not the model, optimizer, data or trainer (group experiment)."""

from hydra_zen import builds

from tabicl_reproduction.training.train import Experiment

# populate_full_signature: without it only run_dir would be a config field.
# run_dir is Hydra's output folder, so train() itself never imports Hydra.
# builds_bases=(Experiment,): the root config types this field as Experiment,
# and OmegaConf only accepts a node that is a subclass of it.
ExperimentConfig = builds(
    Experiment,
    populate_full_signature=True,
    builds_bases=(Experiment,),
    run_dir="${hydra:runtime.output_dir}",
)
