#!/bin/bash
#SBATCH --job-name=jrr-ecoli-submit
#SBATCH --account=bgis-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%j_%x.out
#
# Step 4: choose the run with the best validation Pearson, unlock the test part once
# (split.unlock_test), predict val + test, write predictions.csv + metadata.json.
# No test metrics are computed; the board scores the submission.
#   cd ecoli_branchmark_jrr && SPLIT=seqid30_s0 CODE_URL=https://github.com/<you>/<repo>/tree/<commit> sbatch 04_submit.sbatch
source "$SLURM_SUBMIT_DIR/common.sh"
SPLIT="${SPLIT:-seqid30_s0}"
if [ -z "$CODE_URL" ]; then echo "set CODE_URL to the code at a fixed commit"; exit 1; fi
echo "host $(hostname) job $SLURM_JOB_ID split $SPLIT"
$PY "$JRR_DIR/select_and_submit.py" \
    --results "$RESULTS_DIR" --split "$SPLIT" \
    --prep "$PREP_DIR/ecoli-growth-rate-campos2018.prep.npz" --emb-root "$EMB_ROOT" \
    --code-url "$CODE_URL" --out "$JRR_DIR/submissions/growth_rate"
