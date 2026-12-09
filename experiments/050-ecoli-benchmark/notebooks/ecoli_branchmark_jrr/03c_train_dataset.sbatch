#!/bin/bash
#SBATCH --job-name=ecotrainds
#SBATCH --account=bgis-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%j_%x.out
#
# Step 3 for one DATASET: every SEED x SPLIT one after another on this node, with the
# yeast 043 settings of 03_train.sbatch (train_cell_model.py). Results go to
# results/<DATASET>/<split>/seed<k>/. A run whose run.json exists is skipped, and a run is
# started only if the last run's duration still fits before the 1 h limit, so a job that
# runs out of time stops cleanly; resubmitting it continues with the missing runs.
#   cd ecoli_branchmark_jrr && DATASET=morphology sbatch 03c_train_dataset.sbatch
#   DATASET=metabolome SPLITS="random_s0" SEEDS="0" sbatch 03c_train_dataset.sbatch
# Gene interaction (40,658 pairs, about 11x the single-gene tasks) does not fit 1 h; it
# runs on the regular A40 partition with a longer limit, same script:
#   DATASET=gene_interaction BUDGET_MIN=710 sbatch --partition=gpuA40x4 --time=12:00:00 \
#       --job-name=ecotrainbabu 03c_train_dataset.sbatch
source "$SLURM_SUBMIT_DIR/common.sh"
DATASET="${DATASET:?set DATASET=morphology|gene_interaction|metabolome|growth_rate}"
read -r TASK DEFAULT_SPLITS < <($PY -c "import sys; sys.path.insert(0, '$JRR_DIR'); from tasks_ecoli import DATASETS as D; d=D['$DATASET']; print(d['task'], ' '.join(d['splits']))")
SPLITS="${SPLITS:-$DEFAULT_SPLITS}"
SEEDS="${SEEDS:-0 1 2}"
ENCODERS="${ENCODERS:-esm2,prot_t5,calm,codon_frequency}"
OUT="$JRR_DIR/results/$DATASET"
BUDGET=$((${BUDGET_MIN:-58} * 60))  # seconds of the job that runs may use (58 of the 1 h limit)
echo "host $(hostname) job $SLURM_JOB_ID dataset $DATASET ($TASK) splits: $SPLITS seeds: $SEEDS"
nvidia-smi --query-gpu=name,memory.total --format=csv
last=0
for seed in $SEEDS; do
    for split in $SPLITS; do
        run="seed$seed"
        if [ -f "$OUT/$split/$run/run.json" ]; then
            echo "skip $split $run: already finished"; continue
        fi
        if [ $((SECONDS + last)) -gt $BUDGET ]; then
            echo "STOP before $split $run: ${SECONDS}s used, last run took ${last}s; resubmit to continue"
            exit 0
        fi
        t0=$SECONDS
        echo "===== $(date +%T) start $split $run"
        $PY "$JRR_DIR/train_cell_model.py" \
            --prep "$PREP_DIR/$TASK.prep.npz" \
            --emb-root "$EMB_ROOT" --encoders "$ENCODERS" \
            --split "$split" --seed "$seed" --run "$run" --out "$OUT" \
            $EXTRA || echo "FAILED $split $run"
        last=$((SECONDS - t0))
        echo "===== $(date +%T) end $split $run (${last}s)"
    done
done
echo "ALL DONE"
