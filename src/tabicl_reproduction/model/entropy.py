"""Attention entropy of the test rows in the ICL transformer.

For each test row, each head and each ICL block, the entropy of its attention
over the training rows is divided by log n (n = number of training rows), so
1 means the attention is spread evenly over all training rows and 0 means it
is on one row. attention_entropy returns the mean over test rows, heads and
ICL blocks.
"""

import math

import torch

from tabicl_reproduction.data import TableSample

from .model import NanoTabICLv2, TransformerBlock


def normalized_entropy(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Entropy / log n of softmax(q k^T / sqrt(d)), one value per query.

    q: [..., n_queries, d], k: [..., n, d], with the same scale as
    scaled_dot_product_attention. Returns [..., n_queries].
    """
    n = k.size(-2)
    if n < 2:
        raise ValueError(f"need at least 2 keys, got {n} (log n would be 0)")
    with torch.autocast(q.device.type, enabled=False):  # keep float32
        scores = q.float() @ k.float().transpose(-2, -1) / math.sqrt(q.size(-1))
        log_w = scores.log_softmax(dim=-1)  # finite even where a weight is 0
        return -(log_w.exp() * log_w).sum(dim=-1) / math.log(n)


@torch.no_grad()
def attention_entropy(model: NanoTabICLv2, table: TableSample) -> float:
    """Mean normalized entropy of the test rows' attention in the ICL blocks.

    Runs one forward pass. Only the test rows' attention to the training rows
    is computed, so the memory stays small even with 15,000 training rows.
    """
    n_test = len(table.X_test)
    if n_test == 0:
        raise ValueError("the table has no test rows")
    per_block: list[float] = []

    def record(q: torch.Tensor, k: torch.Tensor) -> None:
        # The keys are the training rows; the test rows are the last queries.
        per_block.append(normalized_entropy(q[..., -n_test:, :], k).mean().item())

    device = next(model.parameters()).device
    x = torch.cat([table.X_train, table.X_test]).unsqueeze(0).to(device)
    y = table.y_train.unsqueeze(0).to(device)
    blocks = [b for b in model.icl_blocks if isinstance(b, TransformerBlock)]
    for block in blocks:
        block.inspect = record
    try:
        model(x, y)
    finally:
        for block in blocks:
            block.inspect = None
    return sum(per_block) / len(per_block)
