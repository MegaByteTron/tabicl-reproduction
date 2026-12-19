import json
from functools import partial

import pytest
import torch

from tabicl_reproduction.training.evaluate import (
    evaluate,
    load_model,
    run_info,
    saved_seed,
)
from tabicl_reproduction.training.evaluator import Evaluator

from .conftest import tiny_model


def perturbed_state() -> dict[str, torch.Tensor]:
    """Weights that differ from a fresh tiny_model's."""
    return {k: v + 1 for k, v in tiny_model().state_dict().items()}


def assert_loaded(model, state) -> None:
    for name, value in state.items():
        assert torch.equal(model.state_dict()[name], value)


def lightning_checkpoint(path, state, eval_state=None, step=5) -> None:
    checkpoint = {
        "global_step": step,
        "state_dict": {f"model.{k}": v for k, v in state.items()},
    }
    if eval_state is not None:
        checkpoint["eval_state_dict"] = eval_state
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def test_load_ckpt_prefers_eval_weights(tmp_path):
    train_state, eval_state = perturbed_state(), perturbed_state()
    eval_state = {k: v * 2 for k, v in eval_state.items()}
    lightning_checkpoint(tmp_path / "a.ckpt", train_state, eval_state)

    model = tiny_model()
    assert load_model(model, tmp_path / "a.ckpt") == 5
    assert_loaded(model, eval_state)


def test_load_ckpt_without_eval_weights_strips_the_prefix(tmp_path):
    state = perturbed_state()
    lightning_checkpoint(tmp_path / "a.ckpt", state)

    model = tiny_model()
    assert load_model(model, tmp_path / "a.ckpt") == 5
    assert_loaded(model, state)


def test_load_from_run_directory(tmp_path):
    best, last = perturbed_state(), {k: v * 3 for k, v in perturbed_state().items()}
    lightning_checkpoint(tmp_path / "checkpoints" / "best.ckpt", best, step=2)
    lightning_checkpoint(tmp_path / "checkpoints" / "last.ckpt", last, step=4)

    model = tiny_model()
    assert load_model(model, tmp_path) == 2  # best is the default
    assert_loaded(model, best)
    assert load_model(model, tmp_path, weights="last") == 4
    assert_loaded(model, last)
    assert load_model(model, tmp_path, weights="model") == 4  # the legacy name


def test_load_legacy_pt(tmp_path):
    state = perturbed_state()
    torch.save({"model": state, "step": 7}, tmp_path / "best.pt")
    torch.save({"model": state, "step": 9}, tmp_path / "model.pt")

    model = tiny_model()
    assert load_model(model, tmp_path) == 7
    assert_loaded(model, state)
    assert load_model(model, tmp_path, weights="model") == 9
    assert load_model(tiny_model(), tmp_path / "best.pt") == 7


def test_missing_weights_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tiny_model(), tmp_path)


def test_evaluate_writes_eval_json(make_sample, tmp_path):
    run_dir = tmp_path / "run"
    lightning_checkpoint(
        run_dir / "checkpoints" / "best.ckpt", perturbed_state(), step=2
    )
    out = tmp_path / "eval"
    evaluator = partial(Evaluator, tables=[make_sample(), make_sample()])
    result = evaluate(
        tiny_model(),
        evaluator,
        checkpoint=str(run_dir),
        device="cpu",
        run_dir=str(out),
    )

    saved = json.loads((out / "eval.json").read_text())
    assert saved["step"] == 2
    assert saved["summary"]["n_datasets"] == 2 == len(result["datasets"])


def test_load_step_checkpoint_and_legacy_step_file(tmp_path):
    new, old = perturbed_state(), {k: v * 3 for k, v in perturbed_state().items()}
    lightning_checkpoint(tmp_path / "checkpoints" / "step_10.ckpt", new, step=10)
    torch.save({"model": old, "step": 20, "seed": 5}, tmp_path / "step_20.pt")

    model = tiny_model()
    assert load_model(model, tmp_path, weights="step_10") == 10
    assert_loaded(model, new)
    assert load_model(model, tmp_path, weights="step_20") == 20
    assert_loaded(model, old)
    with pytest.raises(FileNotFoundError):
        load_model(model, tmp_path, weights="step_30")


def test_saved_seed(tmp_path):
    state = perturbed_state()
    lightning_checkpoint(tmp_path / "checkpoints" / "step_10.ckpt", state, step=10)
    seeded = torch.load(tmp_path / "checkpoints" / "step_10.ckpt", weights_only=True)
    seeded["seed"] = 3
    torch.save(seeded, tmp_path / "checkpoints" / "step_10.ckpt")
    lightning_checkpoint(tmp_path / "checkpoints" / "last.ckpt", state)
    torch.save({"model": state, "step": 20, "seed": 5}, tmp_path / "step_20.pt")
    torch.save({"model": state, "step": 9}, tmp_path / "model.pt")

    assert saved_seed(tmp_path, "step_10") == 3
    assert saved_seed(tmp_path / "checkpoints" / "step_10.ckpt") == 3
    assert saved_seed(tmp_path, "step_20") == 5  # legacy layout
    assert saved_seed(tmp_path, "last") is None  # recorded no seed
    assert saved_seed(tmp_path, "model") is None


@pytest.mark.parametrize("layout", ["new", "old"])
def test_run_info_reads_both_run_layouts(tmp_path, make_run, layout):
    # old: runs trained before the Lightning refactor (cfg.seed, epochs * steps_per_epoch)
    make_run(tmp_path, {"model": 20}, seed=5, layout=layout, use_qassmax=False)
    info = run_info(tmp_path)
    assert (info.seed, info.total_steps) == (5, 20)
    assert info.config.model.use_qassmax is False
