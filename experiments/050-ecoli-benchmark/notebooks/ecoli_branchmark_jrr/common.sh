# Shared settings for the ecoli_branchmark_jrr jobs. Sourced by the .sbatch scripts.
export TORCHCELL_SRC=/projects/bgis/torchcell
export PY=/projects/bgis/rji2/tools/conda_envs/torchcell/bin/python
# The E. coli datasets and genomes were already downloaded here by the processing notebook.
export DATA_ROOT=/projects/bgis/torchcell/experiments/050-ecoli-benchmark/notebooks
export TC_DATA_URL=http://torchcell-database.ncsa.illinois.edu:8724
export JRR_DIR=$TORCHCELL_SRC/experiments/050-ecoli-benchmark/notebooks/ecoli_branchmark_jrr
export PREP_DIR=$DATA_ROOT/data/torchcell/experiments/050-ecoli-benchmark/cell_model_prep
export EMB_ROOT=$DATA_ROOT/data/torchcell/experiments/050-ecoli-benchmark/embeddings
export RESULTS_DIR=$JRR_DIR/results/growth_rate
cd "$TORCHCELL_SRC" || exit 1
