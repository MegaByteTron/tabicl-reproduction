#!/bin/bash
# Runs one Python command on a GPU, e.g. scoring a run's checkpoints. Usage,
# from the repo checkout (everything after the file name is passed to python):
#   mkdir -p logs && sbatch cluster/gpu.sbatch -m tabicl_reproduction.score <run dir> --device cuda
# Another partition: sbatch --partition=gpu-teaching-9m cluster/gpu.sbatch ...

# Use the gpu-teaching-2h partition (2 hour limit).
#SBATCH --partition=gpu-teaching-2h
# Ask for one GPU on the node.
#SBATCH --gpus-per-node=1
# Reserve 8 CPU cores, as the training presets do.
#SBATCH --cpus-per-task=8
# Write everything the job prints to logs/<job id>.out (the logs/ folder must exist).
#SBATCH --output=logs/%j.out

# Start the container (--nv makes the GPU visible inside, -B mounts the shared
# datasets folder) and run python with the arguments given to sbatch.
apptainer run --nv -B /home/space/datasets oras://ghcr.io/megabytetron/tabicl-reproduction:latest-sif python "$@"
