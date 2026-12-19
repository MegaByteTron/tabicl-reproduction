import numpy as np
import pytest
import torch

from tabicl_reproduction.model.model import NanoTabICLv2


@pytest.fixture(autouse=True)
def seed():
    """Make every test reproducible (the prior uses global RNGs)."""
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.fixture(scope="session")
def model():
    """A small classification model, fast enough for tests."""
    return NanoTabICLv2(
        max_classes=10,
        out_dim=10,
        col_num_blocks=1,
        row_num_blocks=1,
        icl_num_blocks=1,
    ).eval()


TINY_MODEL = {
    "_target_": "tabicl_reproduction.model.model.NanoTabICLv2",
    "max_classes": 10,
    "out_dim": "${.max_classes}",  # as in a real run's config
    "embed_dim": 16,
    "col_num_blocks": 1,
    "row_num_blocks": 1,
    "icl_num_blocks": 1,
    "col_nhead": 2,
    "row_nhead": 2,
    "icl_nhead": 2,
}


@pytest.fixture
def make_run():
    """Factory of fake training run folders with a tiny model.

    layout="new" is a Lightning run (experiment.seed, checkpoints/<name>.ckpt);
    layout="old" is one trained before the refactor (cfg.seed, epochs and
    steps_per_epoch, <name>.pt). weights maps a weights name to its step; a
    seed in saved_seed is recorded in the weights, as training does.
    """
    from hydra_zen import instantiate, save_as_yaml

    def make(
        run_dir,
        weights=None,
        seed=42,
        saved_seed=None,
        layout="new",
        total_steps=None,
        **switches,
    ):
        weights = weights or {"model": 1000}
        total_steps = total_steps or max(weights.values())
        model_config = {**TINY_MODEL, **switches}
        (run_dir / ".hydra").mkdir(parents=True)
        model = instantiate(model_config)
        if layout == "new":
            config = {"experiment": {"seed": seed, "max_steps": total_steps}}
            (run_dir / "checkpoints").mkdir()
        else:
            config = {"cfg": {"seed": seed}, "epochs": 2, "steps_per_epoch": 1}
            config["steps_per_epoch"] = total_steps // 2
        save_as_yaml({**config, "model": model_config}, run_dir / ".hydra/config.yaml")
        for name, step in weights.items():
            if layout == "new":
                state_dict = {f"model.{k}": v for k, v in model.state_dict().items()}
                state = {"state_dict": state_dict, "global_step": step}
                path = (
                    run_dir
                    / "checkpoints"
                    / f"{'last' if name == 'model' else name}.ckpt"
                )
            else:
                state = {"model": model.state_dict(), "step": step}
                path = run_dir / f"{name}.pt"
            if saved_seed is not None:
                state["seed"] = saved_seed
            torch.save(state, path)
        return run_dir

    return make
