#!/bin/bash
# The only cluster entry point: one training run as one SLURM job.
#
# Run it from the repo root; everything after the script name goes to Hydra:
#   mkdir -p outputs/slurm        # once: SLURM does not create the log folder
#   sbatch cluster/train.sbatch model=small
# Flags given to sbatch override the defaults below, for example a 9-minute test:
#   sbatch --partition=gpu-teaching-9m --time=00:09:00 cluster/train.sbatch model=tiny
# Another image: IMAGE=oras://ghcr.io/megabytetron/tabicl-reproduction:<tag>-sif sbatch ...

# Job name shown by squeue.
#SBATCH --job-name=tabicl
# Queue to wait in. A job is killed at the time limit of its partition.
#SBATCH --partition=gpu-teaching-2h
# Kill the job after 2 hours at the latest (must fit the partition's limit).
#SBATCH --time=02:00:00
# Ask for one GPU.
#SBATCH --gpus-per-node=1
# 8 CPU cores. SLURM_CPUS_PER_TASK=8 also sets the number of prior workers.
#SBATCH --cpus-per-task=8
# 32 GB of RAM.
#SBATCH --mem=32G
# Send SIGTERM 180 s (3 min) before the time limit. Lightning catches it and
# saves checkpoints/on_exception.ckpt, so you can resume. "scancel <jobid>"
# also sends SIGTERM, so a cancelled run is saved too.
#SBATCH --signal=TERM@180
# Everything the job prints goes here (%j = job id). The folder must exist.
#SBATCH --output=outputs/slurm/%j.out

set -euo pipefail

IMAGE="${IMAGE:-oras://ghcr.io/megabytetron/tabicl-reproduction:latest-sif}"
# online = log to W&B (keys come from .env); use WANDB_MODE=offline without internet.
export WANDB_MODE="${WANDB_MODE:-online}"

# Apptainer passes the host environment (SLURM_*, WANDB_*) into the container and
# starts in the current folder, which is under $HOME and therefore mounted. So the
# code, .env and outputs/ are the ones of your checkout. --nv makes the GPU visible,
# --bind adds the shared datasets folder. "$@" are your Hydra overrides.
srun apptainer exec --nv --bind /home/space/datasets "$IMAGE" python -m scripts.train "$@"
