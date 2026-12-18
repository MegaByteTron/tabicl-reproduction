"""cluster/train.sbatch: its settings and the command it builds.

Nothing real runs: sbatch is never called, and srun and apptainer are fakes.
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "cluster" / "train.sbatch"
DOCKERFILE = ROOT / ".devcontainer" / "Dockerfile"
IMAGE = "oras://ghcr.io/megabytetron/tabicl-reproduction:latest-sif"
COMMAND = (
    'srun apptainer exec --nv --bind /home/space/datasets "$IMAGE" '
    'python -m scripts.train "$@"'
)


def sbatch_options() -> dict[str, str]:
    lines = SCRIPT.read_text().splitlines()
    matches = [re.match(r"#SBATCH --([\w-]+)=(.*)", line) for line in lines]
    return {m[1]: m[2] for m in matches if m}


def test_sbatch_defaults():
    assert sbatch_options() == {
        "job-name": "tabicl",
        "partition": "gpu-teaching-2h",
        "time": "02:00:00",
        "gpus-per-node": "1",
        "cpus-per-task": "8",
        "mem": "32G",
        "signal": "TERM@180",
        "output": "outputs/slurm/%j.out",
    }


def test_script_body():
    text = SCRIPT.read_text()
    assert text.startswith("#!/bin/bash\n")
    assert "\nset -euo pipefail\n" in text
    assert f'IMAGE="${{IMAGE:-{IMAGE}}}"' in text
    assert COMMAND in text.splitlines()
    code = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    for forbidden in ("--requeue", "scontrol", "trap", "ssh"):
        assert forbidden not in code
    assert not re.search(r"\b(for|while|until)\b", code)


def test_bash_syntax_is_valid():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


@pytest.fixture
def fake_bin(tmp_path):
    """srun runs its arguments; apptainer only writes its arguments to a file."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "apptainer.log"
    (bin_dir / "srun").write_text('#!/bin/bash\nexec "$@"\n')
    (bin_dir / "apptainer").write_text(
        f'#!/bin/bash\nprintf "%s\\n" "$@" > "{log}"\n'
        f'echo "WANDB_MODE=$WANDB_MODE" >> "{log}"\n'
    )
    for tool in bin_dir.iterdir():
        tool.chmod(0o755)
    return bin_dir, log


def run_script(fake_bin, *args: str, **env: str) -> list[str]:
    bin_dir, log = fake_bin
    base = {k: v for k, v in os.environ.items() if k not in ("IMAGE", "WANDB_MODE")}
    base["PATH"] = f"{bin_dir}:{base['PATH']}"
    subprocess.run(
        ["bash", str(SCRIPT), *args], env=base | env, check=True, cwd=ROOT, timeout=30
    )
    return log.read_text().splitlines()


def test_builds_the_container_command(fake_bin):
    lines = run_script(fake_bin, "model=tiny", "experiment.max_steps=5")
    assert lines == [
        "exec",
        "--nv",
        "--bind",
        "/home/space/datasets",
        IMAGE,
        "python",
        "-m",
        "scripts.train",
        "model=tiny",
        "experiment.max_steps=5",
        "WANDB_MODE=online",
    ]


def test_image_and_wandb_mode_can_be_overridden(fake_bin):
    lines = run_script(fake_bin, "model=tiny", IMAGE="my.sif", WANDB_MODE="offline")
    assert lines[4] == "my.sif"
    assert lines[-1] == "WANDB_MODE=offline"


def test_dockerfile_has_no_slurm_wrappers():
    text = DOCKERFILE.read_text()
    assert "sbatch" not in text and "scontrol" not in text and "ssh" not in text
    assert 'ENV PYTHONPATH="src:$PYTHONPATH"' in text
    assert "/srv/repo/src" not in text
