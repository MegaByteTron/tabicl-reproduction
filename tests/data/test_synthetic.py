import numpy as np
import pytest
import torch

from tabicl_reproduction.data import PriorDataset, synthetic


def test_prior_sample_runs_through_model(check_sample, run_model):
    sample = PriorDataset(n_samples=128, max_features=10).sample()
    check_sample(sample)
    assert (len(sample.X_train), len(sample.X_test)) == (102, 26)  # 80/20
    run_model(sample)


def test_prior_exact_row_counts():
    sample = PriorDataset(n_train=60, n_test=20, max_features=5).sample()
    assert (len(sample.X_train), len(sample.X_test)) == (60, 20)


def test_prior_fraction():
    sample = PriorDataset(n_test=0.25, n_samples=200, max_features=5).sample()
    assert (len(sample.X_train), len(sample.X_test)) == (150, 50)


def test_prior_random_table_size():
    prior = PriorDataset(n_samples=50, max_samples=200, max_features=3)
    sizes = []
    for _ in range(8):
        sample = prior.sample()
        n_rows = len(sample.X_train) + len(sample.X_test)
        assert 50 <= n_rows <= 200
        assert len(sample.X_test) == round(0.2 * n_rows)  # 80/20
        sizes.append(n_rows)
    assert len(set(sizes)) > 1


def test_prior_shuffles_columns(monkeypatch):
    # Column i of the fake prior is filled with the value i, so the values in X
    # show where each column ended up.
    def fake_prior(x_cat_sizes, y_cat_sizes, n_rows):
        columns = {f"x_{i}": torch.full((n_rows, 1), float(i)) for i in range(8)}
        columns["y_0"] = (torch.arange(n_rows) % 2).unsqueeze(-1)
        return columns

    monkeypatch.setattr(synthetic, "randlogint", lambda low, high: 8)
    monkeypatch.setattr(synthetic, "rand_dataset_filtered", fake_prior)
    orders = [PriorDataset(n_samples=20).sample().X_train[0].tolist() for _ in range(3)]
    for order in orders:
        assert sorted(order) == list(range(8))  # every column once
    assert any(order != list(range(8)) for order in orders)


def seeded(seed: int = 0) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def test_group_shares_shape_and_stacks_tables(check_sample):
    prior = PriorDataset(n_samples=60, max_features=6, group_size=3)
    group = prior.sample_group()
    n_features = group.X_train.shape[2]
    assert group.X_train.shape == (3, 48, n_features)
    assert group.X_test.shape == (3, 12, n_features)
    assert group.y_train.shape == (3, 48) and group.y_test.shape == (3, 12)
    assert group.dataset_id is None and group.categorical_features == ()
    for table in zip(*group, strict=True):  # each table is valid on its own
        check_sample(table)


def test_group_shape_is_drawn_once_per_group_and_varies_across_groups():
    prior = PriorDataset(n_samples=50, max_samples=200, max_features=8, group_size=2)
    shapes = set()
    for _ in range(12):
        group = prior.sample_group()
        shapes.add((group.X_train.shape[1], group.X_train.shape[2]))
    assert len(shapes) > 1


def test_classes_differ_within_a_group():
    seeded()
    prior = PriorDataset(n_samples=60, max_features=4, group_size=4)
    counts = set()
    for _ in range(10):
        group = prior.sample_group()
        counts.add(len(set((group.y_train.amax(dim=1) + 1).tolist())))
    assert max(counts) > 1  # some group mixes class counts


def test_labels_are_encoded_per_table():
    group = PriorDataset(n_samples=80, max_features=4, group_size=4).sample_group()
    for y_train, y_test in zip(group.y_train, group.y_test, strict=True):
        n_classes = int(y_train.max()) + 1
        assert y_train.unique().tolist() == list(range(n_classes))
        assert y_test.max() < n_classes and y_test.min() >= -1


def test_group_size_one_is_todays_single_tables():
    prior = PriorDataset(n_samples=60, max_samples=120, max_features=5)
    assert prior.group_size == 1
    seeded(3)
    expected = [prior.sample() for _ in range(3)]
    seeded(3)
    stream = iter(prior)
    for table in expected:
        got = next(stream)
        assert got.X_train.ndim == 2
        for a, b in zip(got, table, strict=True):
            assert torch.equal(a, b)
    # A group of one draws the same random numbers, with a leading dimension.
    seeded(3)
    group = PriorDataset(
        n_samples=60, max_samples=120, max_features=5, group_size=1
    ).sample_group()
    for a, b in zip(group, expected[0], strict=True):
        assert torch.equal(a[0], b)


def test_iterating_with_a_group_size_yields_groups():
    group = next(iter(PriorDataset(n_samples=40, max_features=3, group_size=2)))
    assert group.X_train.ndim == 3 and len(group.X_train) == 2


def test_group_size_must_be_positive():
    with pytest.raises(ValueError, match="group_size"):
        PriorDataset(group_size=0)
