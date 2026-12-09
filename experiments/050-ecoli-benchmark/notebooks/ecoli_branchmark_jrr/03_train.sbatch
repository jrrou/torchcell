#!/bin/bash
#SBATCH --job-name=ecotrain
#SBATCH --account=bgis-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%j_%x.out
#
# Step 3: train CellModel043 on one split with the yeast 043 settings (fixed 50 epochs)
# NOTE: no early stopping; 
# best_model.pt = minimum validation loss). --max-minutes 50 only guards
# the 1 h job limit: a run it cuts says so in run.json (cut_by_time_guard).
# The test part is never read here. Run it several times (seeds, hyperparameters),
# each under its own RUN name; step 4 picks the run with the best validation Pearson.
#   cd ecoli_branchmark_jrr && SPLIT=seqid30_s0 SEED=0 sbatch 03_train.sbatch
#   SPLIT=seqid30_s0 SEED=1 RUN=lr3e-4_s1 EXTRA="--lr 3e-4" sbatch 03_train.sbatch
source "$SLURM_SUBMIT_DIR/common.sh"
SPLIT="${SPLIT:-seqid30_s0}"
SEED="${SEED:-0}"
RUN="${RUN:-seed$SEED}"
ENCODERS="${ENCODERS:-esm2,prot_t5,calm,codon_frequency}"
echo "host $(hostname) job $SLURM_JOB_ID split $SPLIT seed $SEED run $RUN encoders $ENCODERS"
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY "$JRR_DIR/train_cell_model_growth_rate.py" \
    --prep "$PREP_DIR/ecoli-growth-rate-campos2018.prep.npz" \
    --emb-root "$EMB_ROOT" --encoders "$ENCODERS" \
    --split "$SPLIT" --seed "$SEED" --run "$RUN" --out "$RESULTS_DIR" \
    --max-minutes 50 $EXTRA
