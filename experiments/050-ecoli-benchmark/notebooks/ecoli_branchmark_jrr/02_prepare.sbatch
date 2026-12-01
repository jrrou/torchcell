#!/bin/bash
#SBATCH --job-name=jrr-ecoli-prepare
#SBATCH --account=bgis-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%j_%x.out
#
# Step 2: run load_task once and cache the task + BW25113 gene context as an npz.
# CPU work; it runs on the interactive partition so nothing runs on a login node.
#   cd ecoli_branchmark_jrr && sbatch 02_prepare.sbatch
source "$SLURM_SUBMIT_DIR/common.sh"
echo "host $(hostname) job $SLURM_JOB_ID"
$PY "$JRR_DIR/prepare_growth_rate.py" --out "$PREP_DIR"
