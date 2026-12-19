import json
import os
import stat
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openml
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, get_worker_info

from .benchmarks import TARGET_OVERRIDES
from .preprocessing import (
    Size,
    finalize,
    resolve_split,
    split_indices,
)
from .table import TableSample

CATEGORICAL_COLUMNS_KEY = b"tabicl_categorical_columns"


@dataclass(frozen=True, slots=True)
class OpenMLDataset(IterableDataset[TableSample]):
    """Real classification tables from OpenML, cached locally as parquet.

    Each dataset is stored by name: <data_dir>/<name>/{features,target}.parquet.
    """

    datasets: Mapping[str, int]  # dataset name -> OpenML id
    data_dir: Path
    n_train: Size = None  # int = rows, float = fraction; see resolve_split
    n_test: Size = None
    max_train: int | None = 2048
    download: bool = True
    seed: int = 42
    # Which random train/test split: 0 is the default split, 1 a second,
    # independent one (TabICLv2 evaluates on two splits per dataset).
    split_seed: int = 0

    def _paths(self, name: str) -> tuple[Path, Path]:
        directory = self.data_dir / name
        return (
            directory / "features.parquet",
            directory / "target.parquet",
        )

    def _ensure_cached(self, name: str) -> tuple[Path, Path]:
        """Download the dataset if it isn't on disk yet; return its file paths."""
        features_path, target_path = self._paths(name)
        if features_path.exists() and target_path.exists():
            return features_path, target_path

        if not self.download:
            raise FileNotFoundError(f"Dataset {name} is not cached in {self.data_dir}")

        dataset_id = self.datasets[name]

        dataset = openml.datasets.get_dataset(
            dataset_id, download_features_meta_data=True
        )
        default_target = dataset.default_target_attribute or ""
        target = TARGET_OVERRIDES.get(dataset_id, default_target)
        if not target or "," in target:
            raise ValueError(
                f"Dataset {dataset_id} ({dataset.name}) has no single target "
                f"column (OpenML default target: {target!r})"
            )
        X, y, categorical, names = dataset.get_data(
            target=target, dataset_format="dataframe"
        )

        if isinstance(y, pd.DataFrame) and y.shape[1] == 1:
            y = y.iloc[:, 0]
        assert isinstance(X, pd.DataFrame) and isinstance(y, pd.Series)
        if list(names) != list(X.columns):
            raise ValueError(
                f"OpenML feature metadata does not match dataset {dataset_id}"
            )
        categorical_names = {
            column for column, is_cat in zip(names, categorical, strict=True) if is_cat
        }
        categorical_names.update(_nominal_columns(dataset))
        # The other label columns would give the answer away, so drop them.
        other_labels = [c for c in default_target.split(",") if c != target]
        X = X.drop(columns=other_labels, errors="ignore")

        features_path.parent.mkdir(parents=True, exist_ok=True)
        categorical_columns = _categorical_columns(X, categorical_names)
        _write_parquet(X, features_path, categorical_columns=categorical_columns)
        _write_parquet(y.to_frame(name="target"), target_path)

        # The data folder is shared on the cluster, so let everyone read it.
        # Only touch this dataset's folder: the root holds other people's data.
        _make_readable(self.data_dir, recursive=False)
        _make_readable(features_path.parent)
        return features_path, target_path

    def _load_dataset(self, name: str) -> tuple[pd.DataFrame, pd.Series]:
        features_path, target_path = self._ensure_cached(name)
        return pd.read_parquet(features_path), pd.read_parquet(target_path)["target"]

    def _categorical_columns(self, name: str, X: pd.DataFrame) -> list[str]:
        features_path, _ = self._paths(name)
        schema = pq.read_schema(features_path)
        metadata = schema.metadata or {}
        if CATEGORICAL_COLUMNS_KEY in metadata:
            columns: list[str] = json.loads(metadata[CATEGORICAL_COLUMNS_KEY])
            if not set(columns).issubset(X.columns):
                raise ValueError(f"Cached categorical metadata does not match {name}")
            return columns

        # A legacy cache may preserve some categories in its schema and
        # materialize others as plain numbers. Get the full list by name.
        dataset = openml.datasets.get_dataset(
            self.datasets[name], download_data=False, download_features_meta_data=True
        )
        declared = _nominal_columns(dataset)
        declared.update(
            column["field_name"]
            for column in json.loads(metadata.get(b"pandas", b"{}")).get("columns", [])
            if column["pandas_type"] == "categorical"
        )
        declared.update(
            field.name for field in schema if pa.types.is_dictionary(field.type)
        )
        return _categorical_columns(X, declared)

    def download_all(self) -> dict[str, Exception]:
        """Download every dataset that isn't on disk yet.

        Keeps going when one fails and returns the failures by dataset name.
        """
        failures = {}
        for name in self.datasets:
            try:
                self._ensure_cached(name)
            except Exception as error:  # report all failures at the end
                failures[name] = error
        return failures

    def load(self, name: str) -> TableSample:
        dataset_id = self.datasets[name]
        X_df, y_series = self._load_dataset(name)

        # Rows without a label can't be trained on or scored, so drop them.
        labeled = y_series.notna().to_numpy()
        X = X_df[labeled]
        codes, _ = pd.factorize(y_series[labeled])
        y = torch.tensor(codes, dtype=torch.long)

        n_rows = len(X)
        if n_rows < 2:
            raise ValueError(f"Dataset {name} has fewer than two rows")

        # Rows are picked at random from the whole table, so large tables
        # are subsampled rather than truncated.
        n_train, n_test = resolve_split(
            n_rows, self.n_train, self.n_test, self.max_train
        )
        # 100_000 is above every OpenML id we use, so no two (dataset, split)
        # pairs share a seed; split_seed=0 keeps the original splits.
        seed = self.seed + dataset_id + 100_000 * self.split_seed
        train_idx, test_idx = split_indices(y, n_train, n_test, seed=seed)
        X_train, X_test, categorical_features = _encode_split(
            X.iloc[train_idx.numpy()],
            X.iloc[test_idx.numpy()],
            self._categorical_columns(name, X_df),
        )
        return finalize(
            X_train,
            y[train_idx],
            X_test,
            y[test_idx],
            dataset_id=dataset_id,
            categorical_features=categorical_features,
        )

    def __iter__(self) -> Iterator[TableSample]:
        # With DataLoader workers, every worker runs this loop; give each one
        # its own share of the datasets so none is loaded twice.
        worker = get_worker_info()
        names = list(self.datasets)
        if worker is not None:
            names = names[worker.id :: worker.num_workers]
        for name in names:
            yield self.load(name)


def _nominal_columns(dataset: openml.datasets.OpenMLDataset) -> set[str]:
    return {
        feature.name
        for feature in dataset.features.values()
        if feature.data_type == "nominal"
    }


def _categorical_columns(X: pd.DataFrame, declared: set[str]) -> list[str]:
    # Keep support for string features, which the tensor loader already encodes.
    return [
        column
        for column in X.columns
        if column in declared or not pd.api.types.is_numeric_dtype(X[column])
    ]


def _encode_split(
    train: pd.DataFrame, test: pd.DataFrame, categorical_columns: list[str]
) -> tuple[torch.Tensor, torch.Tensor, tuple[tuple[int, int], ...]]:
    train, test = train.copy(), test.copy()
    categorical_features = []
    for index, column in enumerate(train.columns):
        if column not in categorical_columns:
            continue
        levels = pd.Categorical(train[column]).remove_unused_categories().categories
        codes = list(range(len(levels)))
        if pd.api.types.is_numeric_dtype(levels) and all(
            float(value).is_integer() and np.float32(value).item() == value
            for value in levels.tolist()
        ):
            codes = [int(value) for value in levels]
        # Allocate both sentinels from the training code space. Match test
        # values to training levels before assigning any code to them.
        used = set(codes)
        missing_code = -1
        while missing_code in used:
            missing_code -= 1
        unseen_code = missing_code - 1
        while unseen_code in used:
            unseen_code -= 1

        lookup = np.asarray([*codes, unseen_code], dtype=np.float32)
        for frame in (train, test):
            values = frame[column]
            indices = levels.get_indexer(values)
            frame[column] = np.where(values.isna(), missing_code, lookup[indices])
        categorical_features.append((index, missing_code))

    def to_tensor(frame: pd.DataFrame) -> torch.Tensor:
        return torch.tensor(frame.to_numpy(dtype=np.float32, na_value=np.nan))

    return to_tensor(train), to_tensor(test), tuple(categorical_features)


def _write_parquet(
    df: pd.DataFrame, path: Path, *, categorical_columns: list[str] | None = None
) -> None:
    # Write to a temporary file and rename, so a job that gets killed
    # mid-write never leaves a broken file that later runs would read.
    tmp_path = path.with_suffix(".tmp")
    table = pa.Table.from_pandas(df)
    if categorical_columns is not None:
        metadata = dict(table.schema.metadata or {})
        metadata[CATEGORICAL_COLUMNS_KEY] = json.dumps(categorical_columns).encode()
        table = table.replace_schema_metadata(metadata)
    pq.write_table(table, tmp_path)
    tmp_path.replace(path)


# Permission bits for owner, group and others ("a" in chmod).
READ_BY_ALL = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
EXECUTE_BY_ALL = stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH


def _make_readable(root: Path, recursive: bool = True) -> None:
    """Like `chmod -R a+rX root`, for the files and folders we own.

    Folders also get the execute bit (the X), which others need to open
    them; with only a+r they could list a folder but not read inside it.
    Paths owned by other users are skipped, since we can't change them.
    """
    uid = os.getuid()
    for path in [root, *root.rglob("*")] if recursive else [root]:
        info = path.stat()
        if info.st_uid != uid:
            continue
        added = READ_BY_ALL | EXECUTE_BY_ALL if path.is_dir() else READ_BY_ALL
        path.chmod(info.st_mode | added)
