from typing import TypedDict
from unittest.mock import patch

import pytest
import torch

from tabicl_reproduction.model.model import (
    InducedTransformerBlock,
    NanoTabICLv2,
    QASSMax,
    TransformerBlock,
)


def test_tensor_operations() -> None:
    x = torch.tensor([1.0, 2.0, 3.0])

    assert x.sum().item() == 6.0


def predict(model, x, y):
    with torch.no_grad():
        return model(x, y)


def test_constant_training_column_is_ignored(model) -> None:
    # Column 0 is 0 in every training row. A test value of 5 would become ~5e8
    # after standardizing; instead the column is 0 for every row, so the
    # predictions are the same as with the training value in the test rows.
    torch.manual_seed(0)
    x = torch.randn(1, 30, 3)
    x[0, :, 0] = 0.0
    y = torch.randint(0, 2, (1, 20))
    x_other = x.clone()
    x_other[0, 20:, 0] = 5.0
    assert torch.allclose(predict(model, x, y), predict(model, x_other, y))


def test_outliers_are_clipped(model) -> None:
    # Test values far outside the training rows are clipped to +-100, so a
    # value of 1e6 and one of 1e9 give the same predictions.
    torch.manual_seed(0)
    x = torch.randn(1, 30, 3)
    y = torch.randint(0, 2, (1, 20))
    x_other = x.clone()
    x[0, 20:, 1], x_other[0, 20:, 1] = 1e6, 1e9
    out = predict(model, x, y)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, predict(model, x_other, y))


class ModelSizes(TypedDict):
    embed_dim: int
    col_num_blocks: int
    row_num_blocks: int
    icl_num_blocks: int
    col_nhead: int
    row_nhead: int
    icl_nhead: int
    n_cls_cols: int
    n_cls_rows: int


MODEL_SIZES: ModelSizes = {
    "embed_dim": 8,
    "col_num_blocks": 1,
    "row_num_blocks": 1,
    "icl_num_blocks": 2,
    "col_nhead": 2,
    "row_nhead": 2,
    "icl_nhead": 2,
    "n_cls_cols": 2,
    "n_cls_rows": 4,
}


def test_target_aware_embedding_defaults_to_true():
    torch.manual_seed(7)
    default = NanoTabICLv2(3, 3, **MODEL_SIZES)
    torch.manual_seed(7)
    explicit = NanoTabICLv2(3, 3, **MODEL_SIZES, target_aware_embedding=True)
    x = torch.randn(1, 7, 3)
    y = torch.tensor([[0, 1, 2, 0]])
    assert default.target_aware_embedding is True
    torch.testing.assert_close(predict(default, x, y), predict(explicit, x, y))


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("max_classes", [3, 0], ids=["classification", "regression"])
def test_target_conditioning_stages(enabled, max_classes):
    model = NanoTabICLv2(max_classes, 3, **MODEL_SIZES, target_aware_embedding=enabled)
    x = torch.randn(2, 7, 3)
    y = torch.tensor([[0, 1, 2, 0], [1, 0, 1, 2]])
    if max_classes == 0:
        y = y.float() / 2
    n_train = y.size(1)
    activations = {}

    def capture(name):
        def hook(_module, _args, output):
            activations[name] = output.detach().clone()

        return hook

    model.x_embed.register_forward_hook(capture("features"))
    model.row_ln.register_forward_hook(capture("rows"))
    column = model.col_blocks[0]
    assert isinstance(column, InducedTransformerBlock)
    with (
        patch.object(column, "col_attn", wraps=column.col_attn) as col_attn,
        patch.object(
            model.icl_blocks[0], "forward", wraps=model.icl_blocks[0].forward
        ) as icl,
        patch.object(
            model.y_embed_in, "forward", wraps=model.y_embed_in.forward
        ) as early,
        patch.object(
            model.y_embed_icl, "forward", wraps=model.y_embed_icl.forward
        ) as late,
    ):
        output = model(x, y)

    col_input = col_attn.call_args.args[0]
    expected_col = activations["features"]
    assert early.call_count == int(enabled)
    with torch.no_grad():
        if enabled:
            torch.testing.assert_close(early.call_args.args[0], y[:, :, None, None])
            expected_col[:, :n_train] += model.y_embed_in(y[:, :, None, None])
        expected_icl = activations["rows"].flatten(-2, -1)
        expected_icl[:, :n_train] += model.y_embed_icl(y[:, :, None])
    torch.testing.assert_close(col_input, expected_col)
    late.assert_called_once()
    torch.testing.assert_close(late.call_args.args[0], y[:, :, None])
    torch.testing.assert_close(icl.call_args.args[0], expected_icl)

    assert output.shape == (2, 3, 3)
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert (model.y_embed_in.weight.grad is not None) == enabled
    for weight in (model.x_embed.weight, model.y_embed_icl.weight):
        assert weight.grad is not None and weight.grad.abs().sum() > 0

    for block in (column.tfm1, *model.icl_blocks):
        assert isinstance(block, TransformerBlock)
        layer = block.ssmax_layer
        assert isinstance(layer, QASSMax)
        assert layer.base_mlp[-1].weight.grad is not None
        assert layer.query_mlp[-1].weight.grad is not None
    assert column.tfm2.ssmax_layer is None
    row = model.row_blocks[0]
    assert isinstance(row, TransformerBlock)
    assert row.ssmax_layer is None
