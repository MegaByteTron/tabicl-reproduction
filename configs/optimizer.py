"""Optimizers (group optimizer: adamw_sf, adamw, muon).

Partial configs: train() calls them with the model's parameters.
hydra_convert="all" passes plain lists/tuples (not OmegaConf objects), which
end up in the optimizer state and must load from a checkpoint safely.
"""

import schedulefree
import torch
from hydra_zen import builds

from tabicl_reproduction.training.optim import muon_adamw

AdamWScheduleFree = builds(
    schedulefree.AdamWScheduleFree,
    zen_partial=True,
    hydra_convert="all",
    populate_full_signature=True,
    # lr=4e-3 (nanoTabPFN's value) diverged around step 600 on the cluster
    # with our 8 tables per step; 1e-3 with a short warm-up trained stably.
    lr=1e-3,
    warmup_steps=200,
    weight_decay=0.0,
)
AdamW = builds(
    torch.optim.AdamW,
    zen_partial=True,
    hydra_convert="all",
    populate_full_signature=True,
    lr=1e-4,  # TabICL's AdamW learning rate
    weight_decay=0.01,
)
Muon = builds(
    muon_adamw, zen_partial=True, hydra_convert="all", populate_full_signature=True
)
