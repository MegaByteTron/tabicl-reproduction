"""Learning rate schedules (group scheduler: constant, warmup_cosine)."""

from hydra_zen import builds

from tabicl_reproduction.training.optim import constant_schedule, warmup_cosine

ConstantSchedule = builds(constant_schedule, zen_partial=True)
WarmupCosine = builds(warmup_cosine, zen_partial=True, populate_full_signature=True)
