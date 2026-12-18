import json
from functools import partial

import pytest
import torch

from tabicl_reproduction.training.evaluate import load_model, main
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


def test_main_writes_eval_json(make_sample, tmp_path):
    from tabicl_reproduction.training.configs import Run

    run_dir = tmp_path / "run"
    lightning_checkpoint(
        run_dir / "checkpoints" / "best.ckpt", perturbed_state(), step=2
    )
    out = tmp_path / "eval"
    evaluator = partial(Evaluator, tables=[make_sample(), make_sample()])
    result = main(
        Run(),
        tiny_model(),
        evaluator,
        checkpoint=str(run_dir),
        device="cpu",
        out_dir=str(out),
    )

    saved = json.loads((out / "eval.json").read_text())
    assert saved["step"] == 2
    assert saved["summary"]["n_datasets"] == 2 == len(result["datasets"])
    assert (out / "metrics.jsonl").exists()
