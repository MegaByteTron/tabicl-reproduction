import math

import pytest
import torch
from torch import nn

from tabicl_reproduction.data import TableSample
from tabicl_reproduction.model.entropy import attention_entropy, normalized_entropy
from tabicl_reproduction.model.model import NanoTabICLv2, TransformerBlock


def small_model(**kwargs) -> NanoTabICLv2:
    return NanoTabICLv2(
        max_classes=3,
        out_dim=3,
        embed_dim=16,
        col_num_blocks=2,
        row_num_blocks=1,
        icl_num_blocks=3,
        col_nhead=2,
        row_nhead=2,
        icl_nhead=2,
        n_cls_rows=8,
        **kwargs,
    )


def random_table(n_train=30, n_test=6, n_cols=3, seed=0) -> TableSample:
    g = torch.Generator().manual_seed(seed)
    return TableSample(
        X_train=torch.randn(n_train, n_cols, generator=g),
        y_train=torch.randint(0, 3, (n_train,), generator=g),
        X_test=torch.randn(n_test, n_cols, generator=g),
        y_test=torch.randint(0, 3, (n_test,), generator=g),
    )


def test_uniform_attention_gives_one():
    k = torch.randn(1, 2, 50, 4)
    h = normalized_entropy(torch.zeros(1, 2, 3, 4), k)  # all scores are 0
    assert h.shape == (1, 2, 3)
    torch.testing.assert_close(h, torch.ones(1, 2, 3))


def test_attention_on_one_row_gives_zero():
    k = torch.zeros(1, 1, 50, 4)
    k[..., 7, 0] = 1.0
    q = torch.zeros(1, 1, 1, 4)
    q[..., 0] = 1000.0  # row 7 scores 500, all others 0
    h = normalized_entropy(q, k)
    assert torch.isfinite(h).all() and h.item() < 1e-6


def test_one_key_raises():
    with pytest.raises(ValueError, match="at least 2 keys"):
        normalized_entropy(torch.randn(1, 1, 3, 4), torch.randn(1, 1, 1, 4))


def test_same_weights_as_the_fast_attention():
    # With v = identity, the fast attention returns its own weights.
    q, k = 2 * torch.randn(2, 4, 5, 8), 2 * torch.randn(2, 4, 40, 8)
    w = nn.functional.scaled_dot_product_attention(
        q, k, torch.eye(40).expand(2, 4, -1, -1)
    )
    expected = -(w * w.log()).sum(-1) / math.log(40)
    torch.testing.assert_close(normalized_entropy(q, k), expected)


def test_hook_sees_what_the_attention_sees(monkeypatch):
    # The hook must get q after QASSMax, exactly as the fast attention gets it.
    model = small_model()
    sdpa_inputs, hook_inputs = [], []
    sdpa = nn.functional.scaled_dot_product_attention

    def record_sdpa(q, k, v):
        sdpa_inputs.append((q, k))
        return sdpa(q, k, v)

    monkeypatch.setattr(nn.functional, "scaled_dot_product_attention", record_sdpa)
    block = model.icl_blocks[0]
    assert isinstance(block, TransformerBlock)
    block.inspect = lambda q, k: hook_inputs.append((q, k))
    table = random_table()
    with torch.no_grad():
        model(torch.cat([table.X_train, table.X_test])[None], table.y_train[None])

    assert len(hook_inputs) == 1
    q, k = hook_inputs[0]
    assert k.size(-2) == len(table.X_train)  # keys are the training rows
    # Blocks run in order: 2 column blocks x 2 attentions, 1 row block, then ICL.
    sdpa_q, sdpa_k = sdpa_inputs[5]
    assert torch.equal(q.flatten(0, 1), sdpa_q) and torch.equal(k.flatten(0, 1), sdpa_k)


@pytest.mark.parametrize("use_qassmax", [True, False])
def test_attention_entropy(use_qassmax, monkeypatch):
    model = small_model(use_qassmax=use_qassmax)
    calls, means = [], []
    entropy = normalized_entropy

    def record(q, k):
        calls.append((q.shape, k.shape))
        means.append(entropy(q, k).mean().item())
        return entropy(q, k)

    monkeypatch.setattr("tabicl_reproduction.model.entropy.normalized_entropy", record)
    h = attention_entropy(model, random_table(n_train=30, n_test=6))
    assert 0 < h <= 1
    # One call per ICL block, on the 6 test rows against the 30 training rows.
    assert calls == [((1, 2, 6, 32), (1, 2, 30, 32))] * 3
    assert h == pytest.approx(sum(means) / 3)  # the mean over all blocks
    assert len(set(means)) == 3  # so the last block alone would fail
    assert all(block.inspect is None for block in model.icl_blocks)


def test_no_test_rows_raises():
    table = random_table(n_test=0)
    with pytest.raises(ValueError, match="no test rows"):
        attention_entropy(small_model(), table)


def test_float32_under_autocast():
    # Under mixed precision the model hands over bf16 q and k.
    q, k = torch.randn(1, 2, 5, 8).bfloat16(), torch.randn(1, 2, 3000, 8).bfloat16()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h = normalized_entropy(q, k)
    assert h.dtype == torch.float32
    torch.testing.assert_close(h, normalized_entropy(q.float(), k.float()))


def test_hooks_are_removed_after_an_error():
    model = small_model()
    table = random_table()
    table.y_train[0] = 5  # more classes than the model has: the forward pass fails
    with pytest.raises(RuntimeError):
        attention_entropy(model, table)
    assert all(block.inspect is None for block in model.icl_blocks)


def test_only_test_rows_are_measured():
    # Test rows don't attend to each other, so a copy of every test row keeps
    # the mean. If training rows were counted, the mean would change.
    model = small_model()
    table = random_table()
    doubled = TableSample(
        table.X_train,
        table.y_train,
        torch.cat([table.X_test, table.X_test]),
        torch.cat([table.y_test, table.y_test]),
    )
    assert attention_entropy(model, doubled) == pytest.approx(
        attention_entropy(model, table), abs=1e-6
    )


def test_measuring_does_not_change_predictions():
    model = small_model()
    table = random_table()
    x = torch.cat([table.X_train, table.X_test])[None]
    with torch.no_grad():
        before = model(x, table.y_train[None])
        attention_entropy(model, table)
        after = model(x, table.y_train[None])
    assert torch.equal(before, after)


def test_largest_needle_size():
    # 15,000 negatives + the needle, 20 test rows, 2 columns.
    h = attention_entropy(small_model(), random_table(15_001, 20, 2))
    assert 0 < h <= 1
