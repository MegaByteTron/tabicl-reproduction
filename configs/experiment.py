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

# MS2 protocol: every variant (full, no target embedding, no QASSMax) and seed
# trains for the same 10k steps and keeps its weights every 1k steps
# (checkpoints/step_<N>.ckpt). The variants are then compared at the same
# step with score.py, so no checkpoint is picked on tabpfn_val (use the
# default evaluator=none; "best" would select on the benchmark).
MS2Config = builds(
    Experiment,
    populate_full_signature=True,
    builds_bases=(ExperimentConfig,),
    run_dir="${hydra:runtime.output_dir}",  # populate_full_signature resets it
    max_steps=10_000,
    save_every=1000,
    eval_every_n_steps=1000,
    checkpoint_every_n_steps=1000,
)
