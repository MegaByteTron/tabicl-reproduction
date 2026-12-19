import math

import pytest
import torch
from torch import nn

from tabicl_reproduction.model.model import NanoTabICLv2, QASSMax


def small_model(max_classes=3, **kwargs) -> NanoTabICLv2:
    return NanoTabICLv2(
        max_classes=max_classes,
        out_dim=3,
        embed_dim=16,
        col_num_blocks=2,
        row_num_blocks=1,
        icl_num_blocks=2,
        col_nhead=2,
        row_nhead=2,
        icl_nhead=2,
        n_cls_rows=8,
        **kwargs,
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


def table(n_train=20, n_test=5, n_cols=3):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, n_train + n_test, n_cols, generator=g)
    return x, torch.randint(0, 3, (1, n_train), generator=g)


def qassmax_layers(model):
    return {name for name, m in model.named_modules() if isinstance(m, QASSMax)}


def test_qassmax_placement():
    # Only where inducing points read the rows (tfm1) and in every ICL block.
    assert qassmax_layers(small_model()) == {
        "col_blocks.0.tfm1.ssmax_layer",
        "col_blocks.1.tfm1.ssmax_layer",
        "icl_blocks.0.ssmax_layer",
        "icl_blocks.1.ssmax_layer",
    }
    assert qassmax_layers(small_model(use_qassmax=False)) == set()


def test_qassmax_settings_use_the_same_random_numbers():
    # One seed must give the same other weights and the same training data.
    torch.manual_seed(0)
    on, after_on = small_model(), torch.rand(3)
    torch.manual_seed(0)
    off, after_off = small_model(use_qassmax=False), torch.rand(3)
    on_weights = on.state_dict()
    for name, weight in off.state_dict().items():
        assert torch.equal(weight, on_weights[name]), name
    assert torch.equal(after_on, after_off)


def test_qassmax_sees_the_number_of_training_rows(monkeypatch):
    seen = []
    forward = QASSMax.forward

    def record(self, q, n):
        seen.append(n)
        return forward(self, q, n)

    monkeypatch.setattr(QASSMax, "forward", record)
    predict(small_model(), *table(n_train=20, n_test=5))
    assert seen == [20] * 4  # 2 column blocks + 2 ICL blocks


def test_qassmax_formula():
    layer = QASSMax(num_heads=2, head_dim=4)
    nn.init.normal_(layer.query_mlp[-1].weight)  # starts at 0: make it count
    q = torch.randn(1, 2, 5, 4)
    base = layer.base_mlp(torch.tensor([[math.log(100)]])).view(1, 2, 1, 4)
    expected = q * base * (1 + torch.tanh(layer.query_mlp(q)))
    torch.testing.assert_close(layer(q, n=100), expected)
    assert not torch.allclose(layer(q, n=10), layer(q, n=1000))


def test_no_qassmax_is_plain_softmax():
    on = small_model()
    off = small_model(use_qassmax=False)
    shared = {k: v for k, v in on.state_dict().items() if "ssmax_layer" not in k}
    off.load_state_dict(shared)
    assert not torch.allclose(predict(on, *table()), predict(off, *table()))

    # A QASSMax that multiplies by 1 (query_mlp starts at 0) must give the
    # same output as the model without it.
    for layer in on.modules():
        if isinstance(layer, QASSMax):
            nn.init.zeros_(layer.base_mlp[-1].weight)
            nn.init.ones_(layer.base_mlp[-1].bias)
    torch.testing.assert_close(predict(on, *table()), predict(off, *table()))


@pytest.mark.parametrize("use_qassmax", [True, False])
@pytest.mark.parametrize("use_target_aware_embedding", [True, False])
@pytest.mark.parametrize("n_train", [10, 2000])
def test_finite_outputs_and_gradients(use_qassmax, use_target_aware_embedding, n_train):
    model = small_model(
        use_qassmax=use_qassmax, use_target_aware_embedding=use_target_aware_embedding
    )
    out = model(*table(n_train=n_train))
    out.square().mean().backward()
    assert out.shape == (1, 5, 3) and torch.isfinite(out).all()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_target_embedding_settings_use_the_same_random_numbers():
    # One seed must give the same other weights and the same training data.
    torch.manual_seed(0)
    on, after_on = small_model(), torch.rand(3)
    torch.manual_seed(0)
    off, after_off = small_model(use_target_aware_embedding=False), torch.rand(3)
    on_weights, off_weights = on.state_dict(), off.state_dict()
    assert set(on_weights) - set(off_weights) == {
        "y_embed_in.weight",
        "y_embed_in.bias",
    }
    for name, weight in off_weights.items():
        assert torch.equal(weight, on_weights[name]), name
    assert torch.equal(after_on, after_off)


@pytest.mark.parametrize("max_classes", [3, 0], ids=["classification", "regression"])
def test_no_target_embedding_is_a_zero_target_embedding(max_classes):
    on = small_model(max_classes)
    off = small_model(max_classes, use_target_aware_embedding=False)
    off.load_state_dict(
        {k: v for k, v in on.state_dict().items() if not k.startswith("y_embed_in")}
    )
    x = torch.randn(1, 25, 3)
    y = torch.randint(0, 3, (1, 20))
    y = y if max_classes else y.float() / 2
    assert not torch.allclose(predict(on, x, y), predict(off, x, y))

    # Adding a zero target embedding must equal not adding it at all.
    nn.init.zeros_(on.y_embed_in.weight)
    nn.init.zeros_(on.y_embed_in.bias)
    torch.testing.assert_close(predict(on, x, y), predict(off, x, y))


def test_targets_still_reach_the_icl_stage():
    off = small_model(use_target_aware_embedding=False)
    x = torch.randn(1, 25, 3)
    y = torch.randint(0, 3, (1, 20))
    assert not torch.allclose(predict(off, x, y), predict(off, x, (y + 1) % 3))


def test_switches_are_keyword_only():
    # 13 positional arguments: the 13th must not silently become a switch.
    with pytest.raises(TypeError):
        NanoTabICLv2(3, 3, 16, 1, 1, 1, 2, 2, 2, 3, 4, 8, False)  # ty: ignore[too-many-positional-arguments]
