from itertools import product

import ms2_examples
import pandas as pd
import pytest
from ms2_analysis import FINAL_STEP
from ms2_examples import dataset_effects, final_scores, plot_effects

SEEDS = (42, 43, 44)
# Extra log loss of each method per dataset and seed index; full is the base.
EXTRA = {
    "full": {"1037": (0, 0, 0), "473": (0, 0, 0)},
    "no_target_embedding": {"1037": (0.1, 0.2, 0.3), "473": (-0.4, -0.5, -0.6)},
    "no_qassmax": {"1037": (0.0, 0.0, 0.3), "473": (0.1, 0.1, 0.1)},
}


@pytest.fixture
def scores() -> pd.DataFrame:
    rows = []
    for (model, extra), (i, seed), table_id, split, step in product(
        EXTRA.items(), enumerate(SEEDS), ("1037", "473"), (0, 1), (1000, FINAL_STEP)
    ):
        rows.append(
            {
                "model": model,
                "seed": seed,
                "checkpoint_step": step,
                "table_id": table_id,
                "split_seed": split,
                "n_train": {"1037": 2048, "473": 100}[table_id],
                # Splits differ, and the early step is far off, so averaging
                # over the wrong rows changes the result.
                "log_loss": 0.5
                + extra[table_id][i]
                + 0.2 * split
                + (5 if step != FINAL_STEP else 0),
                "accuracy": 0.8 - 0.1 * split,
                "roc_auc": 0.9,
                "ece": 0.05 * (i + 1),
            }
        )
    return pd.DataFrame(rows)


def test_effects_are_ablation_minus_full_over_seeds(scores):
    effects = dataset_effects(scores).set_index(["comparison", "table_id"])
    row = effects.loc[("no_target_embedding", "1037")]
    assert row[["mean", "min", "max"]].tolist() == pytest.approx([0.2, 0.1, 0.3])
    assert row["dataset"] == "adaprior" and row["n_train"] == 2048
    worse = effects.loc[("no_target_embedding", "473")]
    assert worse["mean"] == pytest.approx(-0.5) and worse["n_train"] == 100
    assert effects.loc[("no_qassmax", "1037"), "max"] == pytest.approx(0.3)
    assert len(effects) == 4


def test_final_scores_average_seeds_and_splits_at_the_last_step(scores):
    table = final_scores(scores, "473")
    assert table.loc["no_target_embedding", "log_loss"] == pytest.approx(0.1)
    assert table.loc["full", "accuracy"] == pytest.approx(0.75)
    assert table.loc["full", "ece"] == pytest.approx(0.1)


def test_plot_names_the_largest_effect_each_way(scores, tmp_path, monkeypatch):
    figures = []
    monkeypatch.setattr(ms2_examples, "save", lambda fig, out: figures.append(fig))
    plot_effects(dataset_effects(scores), tmp_path / "examples.pdf")
    labels = [{text.get_text() for text in ax.texts} for ax in figures[0].axes]
    # Each panel names its lowest and highest dataset; here both datasets.
    assert labels == [{"adaprior", "cjs"}, {"adaprior", "cjs"}]


def test_plot_writes_the_figure(scores, tmp_path):
    outfile = tmp_path / "examples.pdf"
    plot_effects(dataset_effects(scores), outfile)
    assert outfile.stat().st_size > 0
