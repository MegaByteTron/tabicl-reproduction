import math
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from sklearn.neighbors import KNeighborsClassifier

from tabicl_reproduction.data import load_data, needle
from tabicl_reproduction.data.needle import (
    CENTERS,
    N_TEST,
    SIZES,
    STD,
    NeedleDataset,
    needle_table,
)
from tabicl_reproduction.viz import DecisionBoundary, show

matplotlib.use("Agg")  # render without a display


def same(a, b):
    return all(torch.equal(u, v) for u, v in zip(a, b, strict=True))


@pytest.mark.parametrize("n", [512, 15000])
def test_counts_and_labels(n, check_sample):
    sample = needle_table(n)
    check_sample(sample)
    assert sample.dataset_id == n
    assert sample.X_train.shape == (n + 1, 2)
    assert torch.bincount(sample.y_train).tolist() == [1] + [n // 4] * 4
    assert sample.X_test.shape == (N_TEST, 2)
    assert sample.y_test.tolist() == [0] * N_TEST


def test_geometry():
    X_train, y_train, X_test, _ = needle_table(15000)
    assert X_train[y_train == 0].tolist() == [[0.0, 0.0]]  # the anchor
    for label, center in enumerate(CENTERS, start=1):
        cluster = X_train[y_train == label]
        assert torch.allclose(cluster.mean(0), center, atol=0.01)
        assert torch.allclose(cluster.std(0), torch.full((2,), STD), atol=0.01)
    assert torch.allclose(X_test.mean(0), torch.zeros(2), atol=0.1)
    assert ((X_test.std(0) > 0.5 * STD) & (X_test.std(0) < 1.5 * STD)).all()


@pytest.mark.parametrize("n", SIZES)
def test_test_points_belong_to_the_anchor(n):
    # Bayes rule for this data: x is class 0 iff x . c < bound for every centre c.
    X_test = needle_table(n).X_test
    bound = (1 - 2 * STD**2 * math.log(n / 4)) / 2
    assert (X_test @ CENTERS.T).max() < bound


def test_seed_fixes_the_data():
    state = torch.get_rng_state()
    a, b, c = needle_table(512, seed=0), needle_table(512, seed=0), needle_table(512, 1)
    assert torch.equal(torch.get_rng_state(), state)  # global state untouched
    assert same(a, b)
    assert not torch.equal(a.X_train, c.X_train)
    assert not torch.equal(a.X_test, c.X_test)


def test_haystacks_are_nested():
    small, big = needle_table(512), needle_table(15000)
    assert torch.equal(small.X_test, big.X_test)
    assert torch.equal(small.X_train[0], big.X_train[0])  # the anchor
    for label in range(1, 5):
        small_cluster = small.X_train[small.y_train == label]
        big_cluster = big.X_train[big.y_train == label]
        assert torch.equal(small_cluster, big_cluster[: len(small_cluster)])


def test_a_table_does_not_depend_on_the_other_sizes():
    alone = next(iter(NeedleDataset(n_negative=1024)))
    in_grid = next(t for t in NeedleDataset() if t.dataset_id == 1024)
    assert same(alone, in_grid)


def test_test_points_are_not_training_rows():
    X_train, _, X_test, _ = needle_table(15000)
    assert not (torch.cdist(X_test, X_train) == 0).any()


def test_through_load_data():
    tables = list(load_data("needle"))
    assert [t.dataset_id for t in tables] == list(SIZES)
    assert same(tables[0], needle_table(SIZES[0]))

    one = list(load_data("needle", n_negative=1024, seed=3))
    assert len(one) == 1 and same(one[0], needle_table(1024, seed=3))

    from_numpy = list(load_data("needle", n_negative=np.arange(512, 2049, 512)))
    assert [t.dataset_id for t in from_numpy] == [512, 1024, 1536, 2048]
    assert type(from_numpy[0].dataset_id) is int


def test_workers_do_not_repeat_tables():
    tables = load_data("needle", n_negative=[512, 1024, 2048], num_workers=2)
    assert sorted(t.dataset_id for t in tables) == [512, 1024, 2048]


@pytest.mark.parametrize("bad", [0, 6, 15004, [512, 6]])
def test_bad_sizes_raise(bad):
    with pytest.raises(ValueError, match="multiple of 4"):
        load_data("needle", n_negative=bad)


def test_fixed_splits():
    with pytest.raises(ValueError, match="fixed sizes"):
        load_data("needle", n_train=10)
    with pytest.raises(ValueError, match="fixed sizes"):
        load_data("needle", n_test=10)


def test_model_runs(run_model):
    run_model(needle_table(512))


def test_decision_boundary_on_needle():
    fig = show(
        needle_table(512),
        # 1-NN: with k=5 the single anchor is always outvoted.
        overlays=[DecisionBoundary(KNeighborsClassifier(1), resolution=20)],
        titles=["needle"],
    )
    plt.close(fig)


def test_command_line(tmp_path, monkeypatch):
    out = tmp_path / "needle.png"
    monkeypatch.setattr(sys, "argv", ["needle", "--out", str(out)])
    needle.main()
    assert out.stat().st_size > 0
