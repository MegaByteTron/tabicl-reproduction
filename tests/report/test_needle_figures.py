import sys
from functools import partial

import needle
import numpy as np
import pandas as pd
import pytest
import torch
from hydra_zen import instantiate, make_config, to_yaml
from needle import (
    final_step,
    nearest_neighbor_accuracy,
    plot_boundaries,
    plot_curves,
    size_label,
)

from tabicl_reproduction.training.configs import TinyModel

RUNS = (("full", 42), ("full", 43), ("no_qassmax", 42), ("no_qassmax", 43))
OFFSET = {"full": 0.0, "no_qassmax": 0.05}


def needle_results(runs=RUNS):
    # Values depend on method, seed, step and size, so mixing any of them up
    # changes a mean.
    rows = []
    for method, seed in runs:
        for step in (5, 10):
            for i, n in enumerate((8, 64)):
                value = OFFSET[method] + 0.2 * (seed - 42) + 0.01 * step - 0.1 * i
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "step": step,
                        "n_negative": n,
                        "n_train": n + 1,
                        "dataset_seed": 0,
                        "accuracy": 0.5 + value,
                        "attention_entropy": 0.2 + value,
                    }
                )
    return pd.DataFrame(rows)


def test_final_step_is_the_last_one_and_every_run_must_have_it(tmp_path):
    df = needle_results()
    assert final_step(df) == 10
    assert final_step(df, 5) == 5
    # One run is missing its last step: refuse instead of falling back to 5.
    incomplete = df[~((df["seed"] == 43) & (df["step"] == 10))]
    with pytest.raises(ValueError, match="no results at step 10 for .* seed 43"):
        final_step(incomplete)
    with pytest.raises(ValueError, match="at step 10"):
        plot_curves(incomplete, tmp_path / "needle.pdf", 10)


def test_size_label():
    assert [size_label(n) for n in (512, 1024, 10240, 15000)] == [
        "512",
        "1K",
        "10K",
        "15K",
    ]


def test_nearest_neighbor_accuracy():
    # With few negatives the anchor is the closest training row for every
    # test point (5 neighbours would be outvoted by the clusters: 0.0).
    assert nearest_neighbor_accuracy((8, 64), dataset_seed=0) == [1.0, 1.0]


def plotted(ax, label):
    (line,) = [line for line in ax.lines if line.get_label() == label]
    return np.asarray(line.get_ydata())


def test_curves_show_the_mean_over_seeds_at_the_last_step(tmp_path):
    fig = plot_curves(needle_results(), tmp_path / "needle.pdf")
    assert (tmp_path / "needle.pdf").stat().st_size > 0
    accuracy, entropy = fig.axes
    # Seeds 42 and 43 at step 10: 0.1 + (0 + 0.2) / 2 at 8, 0.1 less at 64.
    for ax, base in [(accuracy, 0.5), (entropy, 0.2)]:
        np.testing.assert_allclose(plotted(ax, "QASSMax"), [base + 0.2, base + 0.1])
        np.testing.assert_allclose(
            plotted(ax, "Plain softmax"), [base + 0.25, base + 0.15]
        )
    np.testing.assert_array_equal(plotted(accuracy, "1-NN"), [1.0, 1.0])


@pytest.mark.parametrize(
    "drop",
    [
        {"method": "no_qassmax", "seed": 43},  # a method has fewer seeds
        {"method": "full", "seed": 43, "n_negative": 64},  # a run has fewer sizes
    ],
)
def test_curves_refuse_uneven_runs(tmp_path, drop):
    df = needle_results()
    mask = pd.Series(True, index=df.index)
    for column, value in drop.items():
        mask &= df[column] == value
    with pytest.raises(ValueError, match="differ in seeds or sizes"):
        plot_curves(df[~mask], tmp_path / "needle.pdf")


def test_accuracy_axis_stays_fixed_with_the_seed_band(tmp_path):
    fig = plot_curves(needle_results(), tmp_path / "needle.pdf", seed_sd=True)
    assert fig.axes[0].get_ylim() == pytest.approx((-0.03, 1.03))


def test_curves_refuse_two_needle_datasets(tmp_path):
    df = needle_results()
    df.loc[df["seed"] == 43, "dataset_seed"] = 1
    with pytest.raises(ValueError, match="one needle dataset seed"):
        plot_curves(df, tmp_path / "needle.pdf")


def test_boundaries_write_pdf(tmp_path):
    models = {
        "full": instantiate(TinyModel(use_qassmax=True)),
        "no_qassmax": instantiate(TinyModel(use_qassmax=False)),
    }
    out = tmp_path / "boundaries.pdf"
    plot_boundaries(models, out, sizes=(8, 64), resolution=10)
    assert out.stat().st_size > 0


def make_run(path, use_qassmax=True, seed=42, step=10):
    model_config = TinyModel(use_qassmax=use_qassmax)
    config = make_config(model=model_config, cfg={"seed": seed})
    (path / ".hydra").mkdir(parents=True)
    (path / ".hydra" / "config.yaml").write_text(to_yaml(config))
    model = instantiate(model_config)
    torch.save({"model": model.state_dict(), "step": step}, path / "model.pt")
    return path


def run_command(tmp_path, monkeypatch, *runs):
    needle_results().to_csv(tmp_path / "needle.csv", index=False)
    # Small tables and grid: the real 1K and 15K tables are slow on a CPU.
    monkeypatch.setattr(
        needle,
        "plot_boundaries",
        partial(needle.plot_boundaries, sizes=(8,), resolution=5),
    )
    argv = ["needle", str(tmp_path / "needle.csv"), "--runs", *map(str, runs)]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(tmp_path)])
    needle.main()


def test_command_writes_all_figures(tmp_path, monkeypatch):
    full = make_run(tmp_path / "full")
    plain = make_run(tmp_path / "plain", use_qassmax=False)
    run_command(tmp_path, monkeypatch, plain, full)
    assert (tmp_path / "needle.pdf").exists()
    assert (tmp_path / "needle_boundaries.pdf").exists()


@pytest.mark.parametrize(
    "runs, error",
    [
        ([{"step": 7}], "step 7"),  # the curves show step 10
        ([{}, {}], "two runs of full"),
        ([{}, {"use_qassmax": False, "seed": 43}], "different seeds"),
    ],
)
def test_command_refuses_before_writing(tmp_path, monkeypatch, runs, error):
    paths = [make_run(tmp_path / f"run{i}", **run) for i, run in enumerate(runs)]
    with pytest.raises(SystemExit, match=error):
        run_command(tmp_path, monkeypatch, *paths)
    assert not (tmp_path / "needle.pdf").exists()
