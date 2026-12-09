#!/bin/bash
#SBATCH --job-name=ecotrainmany
#SBATCH --account=bgis-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%j_%x.out
#
# Step 3, several runs one after another on the same node: every SEED for every SPLIT,
# same settings as 03_train.sbatch. A run whose run.json already exists is skipped, so if
# the 1 h limit cuts the job, resubmitting it continues with the runs that are missing.
#   cd ecoli_branchmark_jrr && SEEDS="1 2" sbatch 03b_train_many.sbatch
#   SPLITS="random_s0 seqid30_s0" SEEDS="1 2" sbatch 03b_train_many.sbatch
source "$SLURM_SUBMIT_DIR/common.sh"
SPLITS="${SPLITS:-random_s0 seqid30_s0 seqid50_s0 position_s0}"
SEEDS="${SEEDS:-1 2}"
ENCODERS="${ENCODERS:-esm2,prot_t5,calm,codon_frequency}"
echo "host $(hostname) job $SLURM_JOB_ID splits: $SPLITS seeds: $SEEDS"
nvidia-smi --query-gpu=name,memory.total --format=csv
for seed in $SEEDS; do
    for split in $SPLITS; do
        run="seed$seed"
        if [ -f "$RESULTS_DIR/$split/$run/run.json" ]; then
            echo "skip $split $run: already finished"; continue
        fi
        echo "===== $(date +%T) start $split $run"
        $PY "$JRR_DIR/train_cell_model_growth_rate.py" \
            --prep "$PREP_DIR/ecoli-growth-rate-campos2018.prep.npz" \
            --emb-root "$EMB_ROOT" --encoders "$ENCODERS" \
            --split "$split" --seed "$seed" --run "$run" --out "$RESULTS_DIR" \
            --max-minutes 50 $EXTRA || echo "FAILED $split $run"
        echo "===== $(date +%T) end $split $run"
    done
done
