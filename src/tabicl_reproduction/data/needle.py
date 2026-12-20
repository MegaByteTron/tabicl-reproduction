"""Needle-in-a-haystack tables.

One anchor training row must stay influential while the number of irrelevant
("negative") training rows grows.

- anchor: one training row at (0, 0), label 0
- negatives: four Gaussian clusters C1 (1, 0), C2 (0, 1), C3 (-1, 0),
  C4 (0, -1) with labels 1-4; n_negative is the total, split equally
- test: 20 points from the same Gaussian around the anchor, all label 0
- every Gaussian has std 0.14 (only std / distance matters: the model
  standardizes each column)

For one seed, every table is cut from the same points: the anchor and the test
points are the same for every size, and n negatives are the first n/4 points
of each cluster, so a bigger haystack contains every smaller one.
"""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import IterableDataset, get_worker_info

from .table import TableSample

SIZES = (512, 1024, 2048, 4096, 8192, 10240, 15000)
MAX_NEGATIVES = 15000
CENTERS = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
STD = 0.14
N_TEST = 20


def check_size(n_negative: int) -> None:
    # A multiple of 4 gives every cluster the same size and n + 1 rows.
    if not (0 < n_negative <= MAX_NEGATIVES and n_negative % 4 == 0):
        raise ValueError(
            f"n_negative must be a multiple of 4 in 4..{MAX_NEGATIVES}, "
            f"got {n_negative}"
        )


def needle_table(n_negative: int, seed: int = 0) -> TableSample:
    """The table with n_negative negatives; dataset_id is n_negative."""
    check_size(n_negative)
    # A local generator: same points for every size, global state untouched.
    g = torch.Generator().manual_seed(seed)
    X_test = STD * torch.randn(N_TEST, 2, generator=g)
    # Always draw the full pool, so a table doesn't depend on the other sizes.
    pool = CENTERS[:, None] + STD * torch.randn(4, MAX_NEGATIVES // 4, 2, generator=g)
    per_cluster = n_negative // 4
    X_train = torch.cat([torch.zeros(1, 2), pool[:, :per_cluster].reshape(-1, 2)])
    y_train = torch.cat(
        [
            torch.zeros(1, dtype=torch.long),
            torch.arange(1, 5).repeat_interleave(per_cluster),
        ]
    )
    y_test = torch.zeros(N_TEST, dtype=torch.long)
    return TableSample(X_train, y_train, X_test, y_test, dataset_id=n_negative)


@dataclass(frozen=True, slots=True)
class NeedleDataset(IterableDataset[TableSample]):
    """One needle table per size in n_negative (an int or a list), in order."""

    n_negative: int | Sequence[int] = SIZES
    seed: int = 0

    def __post_init__(self) -> None:
        for n in self.sizes():  # fail when the loader is made, not mid-run
            check_size(n)

    def sizes(self) -> list[int]:
        n = self.n_negative
        # int(): numpy integers (e.g. from np.arange) work too.
        return [int(m) for m in n] if isinstance(n, Iterable) else [int(n)]

    def __iter__(self) -> Iterator[TableSample]:
        sizes = self.sizes()
        # With DataLoader workers, give each worker its own share of the sizes.
        worker = get_worker_info()
        if worker is not None:
            sizes = sizes[worker.id :: worker.num_workers]
        for n in sizes:
            yield needle_table(n, self.seed)


def mark_anchor(ax, sample, view) -> None:
    """show() overlay: draw the anchor (row 0) as a big white triangle."""
    # Imported here: plotting is only needed for figures.
    from tabicl_reproduction.viz import to_numpy

    x, y = view.transform(to_numpy(sample.X_train[:1]))[0]
    ax.scatter(x, y, marker="^", s=80, c="white", edgecolors="black", zorder=5)


def main() -> None:
    import argparse

    from tabicl_reproduction.viz import show

    parser = argparse.ArgumentParser(description="Plot the 1K and 15K needle tables.")
    parser.add_argument(
        "--out", type=Path, default=Path("report/ms2/figures/needle_data.pdf")
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tables = [needle_table(n, args.seed) for n in (1024, 15000)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    show(
        tables,
        args.out,
        overlays=[mark_anchor],
        titles=["1K negatives", "15K negatives"],
        # All rows: the default 400 would almost always drop the anchor.
        max_points=max(len(t.X_train) + len(t.X_test) for t in tables),
    )
    print(f"Saved {args.out}")


if __name__ == "__main__":
    # uv run python -m tabicl_reproduction.data.needle [--out PATH] [--seed N]
    main()
