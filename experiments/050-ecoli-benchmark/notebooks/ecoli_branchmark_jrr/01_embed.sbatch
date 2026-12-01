#!/bin/bash
#SBATCH --job-name=jrr-ecoli-embed
#SBATCH --account=bgis-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%j_%x.out
#
# Step 1: frozen per-gene embeddings of both E. coli genomes (the model's gene tokens).
# Writes $EMB_ROOT/<model>/<assembly_set>.npz; a model already embedded is skipped.
#   cd ecoli_branchmark_jrr && sbatch 01_embed.sbatch     # esm2, prot_t5, codon_frequency
#   MODELS=calm sbatch 01_embed.sbatch                     # CaLM (CPU, one sequence a call), separate job
source "$SLURM_SUBMIT_DIR/common.sh"
MODELS="${MODELS:-esm2 prot_t5 codon_frequency}"
echo "host $(hostname) job $SLURM_JOB_ID models: $MODELS"
nvidia-smi --query-gpu=name,memory.total --format=csv
for model in $MODELS; do
    if [ -f "$EMB_ROOT/$model/ecoli_K12_BW25113_ASM75055v1.npz" ]; then
        echo "skip $model: already embedded"; continue
    fi
    $PY experiments/050-ecoli-benchmark/scripts/embed_genes.py --model "$model" || exit 1
done
