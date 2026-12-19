"""Training data (group data: prior)."""

from hydra_zen import builds

from tabicl_reproduction.data import load_data

PriorData = builds(
    load_data,
    dataset="prior",
    n_train=0.8,
    # Tables of 400 to 2,560 rows, log-uniform: 400 is where the paper's
    # stage 2 starts (App. B.1), and 80% of 2,560 is 2,048 training rows,
    # the most any tabpfn_val table has.
    n_samples=400,
    max_samples=2560,
    min_features=2,
    max_features=100,
    max_classes="${model.max_classes}",
    # One prior worker per CPU that SLURM gives the job; 0 = no workers.
    num_workers="${oc.decode:${oc.env:SLURM_CPUS_PER_TASK,0}}",
    prefetch_factor=4,
    # Same-shape tables per forward pass (TabICLv2 stage 1 uses 4). An update
    # sees group_size * experiment.accum_steps tables.
    group_size=4,
)
