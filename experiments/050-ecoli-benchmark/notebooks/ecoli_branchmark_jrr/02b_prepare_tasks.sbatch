#!/bin/bash
#SBATCH --job-name=ecoprepareall
#SBATCH --account=bgis-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%j_%x.out
#
# Step 2 for the other tasks: load_task once per DATASET and cache it (prepare_task.py):
# (A dataset whose prep npz exists is skipped)
# For example:
# cd ecoli_branchmark_jrr && sbatch 02b_prepare_tasks.sbatch
# DATASETS="metabolome" sbatch 02b_prepare_tasks.sbatch
source "$SLURM_SUBMIT_DIR/common.sh"
DATASETS="${DATASETS:-morphology gene_interaction metabolome}"
echo "host $(hostname) job $SLURM_JOB_ID datasets: $DATASETS"
for ds in $DATASETS; do
    task=$($PY -c "import sys; sys.path.insert(0, '$JRR_DIR'); from tasks_ecoli import DATASETS; print(DATASETS['$ds']['task'])")
    if [ -f "$PREP_DIR/$task.prep.npz" ]; then echo "skip $ds: $PREP_DIR/$task.prep.npz exists"; continue; fi
    echo "===== $(date +%T) prepare $ds ($task)"
    $PY "$JRR_DIR/prepare_task.py" --dataset "$ds" --out "$PREP_DIR" || echo "FAILED $ds"
done
