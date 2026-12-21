#!/bin/bash
#SBATCH --job-name=thread-map-gpu
#SBATCH --partition=AI
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=gpu_benchmark_%j.out
#SBATCH --error=gpu_benchmark_%j.err
#
# Compiles and runs the block-level benchmark (checks first, then three runs),
# the 32-bit 3D reference and the power trace on one A100.
# Submit from the repository root:   sbatch gpu/gpu_benchmark.sbatch
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
srun --container-image=docker://nvcr.io#nvidia/cuda:12.4.1-devel-ubuntu22.04 \
     --container-mounts="$REPO:$REPO" --container-workdir="$REPO/gpu" \
     bash -c 'set -e
       for src in bench bench_ref32 power_trace; do
         nvcc -O3 -std=c++14 -o $src $src.cu -L/usr/local/cuda/lib64/stubs -lnvidia-ml -lpthread
       done
       ./bench check > bench_check.txt
       if grep -q WRONG bench_check.txt; then echo "a kernel failed its check"; exit 1; fi
       for r in 1 2 3; do echo "##### run $r"; ./bench; done > bench_results.txt
       for r in 1 2 3; do echo "##### run $r"; ./bench_ref32; done > bench_ref32_results.txt
       ./power_trace'
