"""Model size (group model: paper, small, tiny)."""

from hydra_zen import builds

from tabicl_reproduction.model import NanoTabICLv2

PaperModel = builds(
    NanoTabICLv2,
    populate_full_signature=True,
    max_classes=10,
    out_dim="${.max_classes}",  # classification: one logit per class
)
# Small size from the nanotabicl README, for experiments that fit in hours.
SmallModel = builds(
    NanoTabICLv2,
    embed_dim=96,
    col_num_blocks=2,
    row_num_blocks=2,
    icl_num_blocks=4,
    col_nhead=4,
    row_nhead=4,
    icl_nhead=4,
    builds_bases=(PaperModel,),
)
# Only for tests and smoke runs.
TinyModel = builds(
    NanoTabICLv2,
    embed_dim=16,
    col_num_blocks=1,
    row_num_blocks=1,
    icl_num_blocks=1,
    col_nhead=2,
    row_nhead=2,
    icl_nhead=2,
    builds_bases=(PaperModel,),
)
