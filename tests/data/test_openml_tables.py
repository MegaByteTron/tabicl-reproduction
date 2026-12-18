import os
from types import SimpleNamespace

import openml
import pandas as pd
import pytest
import torch

from tabicl_reproduction.data import OpenMLDataset
from tabicl_reproduction.data.benchmarks import TARGET_OVERRIDES
from tabicl_reproduction.data.openml_tables import _write_parquet
from tabicl_reproduction.data.preprocessing import encode_labels, split_indices

FAKE = {"fake_dataset": 1}  # the dataset written by the cached_dataset fixture


def test_openml_from_cache(cached_dataset, check_sample, run_model):
    ds = OpenMLDataset(datasets=FAKE, data_dir=cached_dataset, download=False)
    sample = next(iter(ds))
    check_sample(sample)
    assert (len(sample.X_train), len(sample.X_test)) == (32, 8)
    run_model(sample)


def test_openml_split_is_reproducible(cached_dataset):
    ds = OpenMLDataset(datasets=FAKE, data_dir=cached_dataset, download=False)
    assert torch.equal(ds.load("fake_dataset").X_train, ds.load("fake_dataset").X_train)


def test_openml_drops_rows_without_a_label(cached_dataset, check_sample):
    target_path = cached_dataset / "fake_dataset" / "target.parquet"
    target = pd.read_parquet(target_path)
    target.loc[[0, 5, 9], "target"] = None  # 3 of the 40 rows are unlabeled
    target.to_parquet(target_path)

    ds = OpenMLDataset(datasets=FAKE, data_dir=cached_dataset, download=False)
    sample = ds.load("fake_dataset")
    check_sample(sample)
    assert len(sample.X_train) + len(sample.X_test) <= 37


def test_openml_respects_max_train(cached_dataset):
    ds = OpenMLDataset(
        datasets=FAKE, data_dir=cached_dataset, download=False, max_train=10
    )
    sample = ds.load("fake_dataset")
    assert (len(sample.X_train), len(sample.X_test)) == (10, 8)


def test_openml_missing_cache_raises(tmp_path):
    ds = OpenMLDataset(datasets=FAKE, data_dir=tmp_path, download=False)
    with pytest.raises(FileNotFoundError):
        next(iter(ds))


class FakeOpenMLDataset:
    default_target_attribute = "label"
    features = {}

    def get_data(self, target, dataset_format):
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": ["x", "y", "x", "y"]})
        y = pd.Series(["p", "q", "p", "q"], name=target)
        return X, y, [False, True], list(X.columns)


@pytest.fixture
def fake_openml(monkeypatch):
    calls = []

    def get_dataset(dataset_id, **kwargs):
        calls.append(dataset_id)
        return FakeOpenMLDataset()

    monkeypatch.setattr(openml.datasets, "get_dataset", get_dataset)
    return calls


@pytest.fixture
def strict_umask():
    """New files are private by default, as on some clusters."""
    old = os.umask(0o077)
    yield
    os.umask(old)


def test_download_makes_everything_readable(tmp_path, fake_openml, strict_umask):
    data_dir = tmp_path / "tabpfn_val"
    OpenMLDataset(datasets={"five": 5, "six": 6}, data_dir=data_dir).download_all()

    paths = [data_dir, *data_dir.rglob("*")]
    assert len(paths) == 7  # root, 2 folders, 4 files
    for path in paths:
        mode = path.stat().st_mode
        assert mode & 0o444 == 0o444, f"{path} not readable by all"
        if path.is_dir():
            assert mode & 0o111 == 0o111, f"{path} cannot be opened by all"
    assert not list(data_dir.rglob("*.tmp"))


def test_download_skips_cached_datasets(tmp_path, fake_openml):
    ds = OpenMLDataset(datasets={"five": 5}, data_dir=tmp_path)
    ds.download_all()
    ds.download_all()
    ds.load("five")
    assert fake_openml == [5]  # downloaded only once


def test_download_reports_multi_target_dataset(tmp_path, monkeypatch):
    class MultiTarget(FakeOpenMLDataset):
        name = "birds"
        default_target_attribute = "a,b"

    def get_dataset(dataset_id, **kwargs):
        return MultiTarget() if dataset_id == 7 else FakeOpenMLDataset()

    monkeypatch.setattr(openml.datasets, "get_dataset", get_dataset)
    failures = OpenMLDataset(
        datasets={"five": 5, "seven": 7}, data_dir=tmp_path
    ).download_all()

    assert list(failures) == ["seven"]
    assert "no single target" in str(failures["seven"])
    assert (tmp_path / "five" / "features.parquet").exists()  # others still stored


def test_download_uses_target_override(tmp_path, monkeypatch):
    class MultiLabel(FakeOpenMLDataset):
        name = "birds"
        default_target_attribute = "a,b"
        features = {1: SimpleNamespace(name="c", data_type="nominal")}

        def get_data(self, target, dataset_format):
            X = pd.DataFrame(
                {
                    "count": [0, 1, 0, 1],
                    "a": [0, 1, 0, 1],
                    "b": [1, 1, 0, 0],
                    "c": [11, 12, 11, 12],
                    "d": [21, 22, 21, 22],
                }
            )
            features = X.drop(columns=target)
            return (
                features,
                X[[target]],
                [False, True, False, True],
                list(features.columns),
            )

    monkeypatch.setattr(openml.datasets, "get_dataset", lambda *a, **kw: MultiLabel())
    monkeypatch.setitem(TARGET_OVERRIDES, 7, "a")
    ds = OpenMLDataset(datasets={"seven": 7}, data_dir=tmp_path)
    failures = ds.download_all()

    assert failures == {}
    features = pd.read_parquet(tmp_path / "seven" / "features.parquet")
    target = pd.read_parquet(tmp_path / "seven" / "target.parquet")["target"]
    assert list(features.columns) == ["count", "c", "d"]
    assert target.tolist() == [0, 1, 0, 1]

    def unexpected_lookup(*args, **kwargs):
        pytest.fail("new parquet cache already contains categorical metadata")

    monkeypatch.setattr(openml.datasets, "get_dataset", unexpected_lookup)
    sample = ds.load("seven")
    assert sample.categorical_features == ((1, -1), (2, -1))
    assert set(sample.X_train[:, 1].tolist()) <= {11, 12}
    assert set(sample.X_train[:, 2].tolist()) <= {21, 22}


def test_openml_split_seed(cached_dataset):
    def test_rows(**kwargs):
        ds = OpenMLDataset(FAKE, cached_dataset, download=False, **kwargs)
        return ds.load("fake_dataset").X_test

    # The second split is a different, reproducible split...
    assert not torch.equal(test_rows(split_seed=0), test_rows(split_seed=1))
    assert torch.equal(test_rows(split_seed=1), test_rows(split_seed=1))
    # ...and split_seed=0 keeps the original split (seed 42 + dataset id).
    assert torch.equal(test_rows(split_seed=0), test_rows())
    assert torch.equal(test_rows(split_seed=1), test_rows(seed=42 + 100_000))


def test_legacy_cache_recovers_integer_categories_and_keeps_split_protocol(
    tmp_path, monkeypatch
):
    folder = tmp_path / "fake_dataset"
    folder.mkdir()
    n_rows = 3000
    y = pd.Series(["z", "a", "m"] * (n_rows // 3), name="target")
    y.iloc[-1] = None
    y.to_frame().to_parquet(folder / "target.parquet")
    labels = torch.tensor(pd.factorize(y.dropna())[0])
    splits = [
        split_indices(labels, 2048, 600, seed=43 + 100_000 * split_seed)
        for split_seed in (0, 1)
    ]
    train, test = splits[0]
    X = pd.DataFrame(
        {
            "row_id": range(n_rows),
            "integer_category": pd.array([-1, -2, 15] * (n_rows // 3), dtype="Int64"),
            "numeric": pd.array([2, 4, 6] * (n_rows // 3), dtype="Int64"),
            "parquet_category": pd.Categorical([70, 80] * (n_rows // 2)),
        }
    )
    # -3 and -4 would collide with the reserved codes if looked up after
    # replacing nulls or casting to the tensor's dtype.
    X.loc[test[:3].tolist(), "integer_category"] = [None, -3, -4]
    X.loc[test[0].item(), "numeric"] = None
    X.to_parquet(folder / "features.parquet")

    calls = []

    def metadata_only(dataset_id, **kwargs):
        calls.append(dataset_id)
        assert kwargs == {"download_data": False, "download_features_meta_data": True}
        return SimpleNamespace(
            features={
                3: SimpleNamespace(name="numeric", data_type="numeric"),
                1: SimpleNamespace(name="target", data_type="nominal"),
                2: SimpleNamespace(name="integer_category", data_type="nominal"),
            }
        )

    monkeypatch.setattr(openml.datasets, "get_dataset", metadata_only)
    for seed, (train, test) in enumerate(splits):
        sample = OpenMLDataset(FAKE, tmp_path, download=False, split_seed=seed).load(
            "fake_dataset"
        )
        assert len(sample.X_train) == 2048
        assert sample.X_train[:, 0].tolist() == train.tolist()
        assert sample.X_test[:, 0].tolist() == test.tolist()
        expected_train, expected_test = encode_labels(labels[train], labels[test])
        assert torch.equal(sample.y_train, expected_train)
        assert torch.equal(sample.y_test, expected_test)
        assert [index for index, _ in sample.categorical_features] == [1, 3]
        if seed == 0:
            assert sample.categorical_features == ((1, -3), (3, -1))
            assert set(sample.X_train[:, 1].tolist()) == {-2, -1, 15}
            assert sample.X_test[:3, 1].tolist() == [-3, -4, -4]
            assert sample.X_test[0, 2] == pytest.approx(
                X.iloc[train.tolist(), 2].mean()
            )
            assert set(sample.X_train[:, 3].tolist()) == {70, 80}
    assert calls == [1, 1]


def test_held_out_values_do_not_change_openml_training_features(cached_dataset):
    features_path = cached_dataset / "fake_dataset" / "features.parquet"
    ds = OpenMLDataset(FAKE, cached_dataset, download=False)
    X, y = ds._load_dataset("fake_dataset")
    _, test = split_indices(torch.tensor(pd.factorize(y)[0]), 32, 8, seed=43)
    before = ds.load("fake_dataset")

    # A held-out-only level that would sort before every training category.
    X.iloc[test.tolist(), 1] = "a"
    X.iloc[test.tolist(), 0] = 1e6
    _write_parquet(X, features_path, categorical_columns=["b"])
    after = ds.load("fake_dataset")

    assert torch.equal(before.X_train, after.X_train)
    assert torch.equal(before.y_train, after.y_train)
    assert after.X_test[:, 1].tolist() == [-2] * 8
