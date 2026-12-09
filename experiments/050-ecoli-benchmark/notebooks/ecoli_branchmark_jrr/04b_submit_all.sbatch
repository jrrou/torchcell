#!/bin/bash
#SBATCH --job-name=ecosuball
#SBATCH --account=bgis-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%j_%x.out
#
# Step 4b: for every board of growth rate, morphology and gene interaction, choose the
# run with the best validation Pearson, unlock the test part once, and fill the board's
# template (submissions/templates/<slug>.csv, from `tc-bench template`). Writes
# submissions/boards/<slug>/{predictions.csv,metadata.json,selection.json}. Uploads
# nothing; the board scores the submission.
#   cd ecoli_branchmark_jrr && CODE_URL=https://github.com/<you>/<repo>/tree/<commit> sbatch 04b_submit_all.sbatch
source "$SLURM_SUBMIT_DIR/common.sh"
if [ -z "$CODE_URL" ]; then echo "set CODE_URL to the code at a fixed commit"; exit 1; fi
echo "host $(hostname) job $SLURM_JOB_ID"
for pair in growth_rate:random_s0 growth_rate:seqid30_s0 growth_rate:seqid50_s0 growth_rate:position_s0 \
            morphology:random_s0 morphology:seqid30_s0 morphology:seqid50_s0 morphology:position_s0 \
            gene_interaction:random_s0 gene_interaction:seqid30_gene_holdout_s0 \
            gene_interaction:seqid50_gene_holdout_s0 gene_interaction:position_gene_holdout_s0; do
    $PY "$JRR_DIR/select_and_submit_task.py" \
        --dataset "${pair%%:*}" --split "${pair##*:}" \
        --results "$JRR_DIR/results" --prep-dir "$PREP_DIR" --emb-root "$EMB_ROOT" \
        --templates "$JRR_DIR/submissions/templates" \
        --code-url "$CODE_URL" --out "$JRR_DIR/submissions/boards" || echo "FAILED $pair"
done
echo "ALL DONE"
