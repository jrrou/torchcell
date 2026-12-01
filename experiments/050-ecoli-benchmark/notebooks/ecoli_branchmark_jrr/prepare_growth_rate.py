"""Cache the E. coli growth-rate benchmark task and its reference genome context.

Runs ``load_task("ecoli-growth-rate-campos2018")`` once (slow on /projects, because it
reads every record) and writes a small npz that the trainer reads in seconds:

- ``context_genes``: locus tags of every protein-coding gene of BW25113, sorted. These
  are the gene tokens of the TorchCell model (the same gene set and order that
  ``experiments/050-ecoli-benchmark/scripts/embed_genes.py`` embeds).
- ``chromosome``, ``rel_midpoint``: each context gene's replicon id and its midpoint
  relative to the replicon length (the model's position term).
- ``sample_gene``: for each benchmark sample, the row of its deleted gene in
  ``context_genes``.
- ``y``, ``sample_key``, ``record_index``: labels and identifiers, in task sample order
  (the order of the pinned split file).
- ``split__<name>__train`` / ``split__<name>__val``: the train and validation indices
  of every pinned split, from ``task.split(name)``. Test indices are NOT stored.

Usage (from the torchcell repo root, with DATA_ROOT and TC_DATA_URL set):

    python experiments/050-ecoli-benchmark/notebooks/ecoli_branchmark_jrr/prepare_growth_rate.py \
        --out <dir>
"""

from __future__ import annotations

import argparse
import os
import os.path as osp
import time

import numpy as np

from torchcell.tasks import load_task

TASK = "ecoli-growth-rate-campos2018"


def main() -> None:
    """Load the task, build the context table, write ``<out>/<TASK>.prep.npz``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, help="directory for the prep npz")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    started = time.perf_counter()
    task = load_task(TASK)
    print(f"load_task: {len(task)} samples in {time.perf_counter() - started:.0f} s")
    genome = task.genome

    context: list[str] = []
    chromosome: list[int] = []
    rel_midpoint: list[float] = []
    for locus in sorted(genome.gene_set):
        gene = genome[locus]
        protein = gene.protein
        if protein is None or len(protein.seq) == 0:
            continue
        length = gene.chromosome_lengths[gene.chromosome]
        context.append(locus)
        chromosome.append(int(gene.chromosome))
        rel_midpoint.append(((gene.start + gene.end) / 2.0) / length)
    print(
        f"context: {len(context)} protein-coding genes of {len(genome.gene_set)}; "
        f"replicons {sorted(set(chromosome))}"
    )

    row = {g: i for i, g in enumerate(context)}
    sample_key = np.array([str(g) for g in task.genes[:, 0]])
    sample_gene = np.array([row[g] for g in sample_key], dtype=np.int64)

    # Only the train and validation indices of each split; the test part stays locked
    # and is unlocked once, by select_and_submit.py, through split.unlock_test.
    split_arrays: dict[str, np.ndarray] = {}
    for name in task.split_names:
        split = task.split(name)
        split_arrays[f"split__{name}__train"] = np.asarray(split.train, dtype=np.int64)
        split_arrays[f"split__{name}__val"] = np.asarray(split.val, dtype=np.int64)
    print(f"splits: {list(task.split_names)}")

    path = osp.join(args.out, f"{TASK}.prep.npz")
    np.savez(
        path,
        split_names=np.array(task.split_names),
        **split_arrays,
        assembly_set=np.array(task.spec.assembly_set),
        context_genes=np.array(context),
        chromosome=np.array(chromosome, dtype=np.int64),
        rel_midpoint=np.array(rel_midpoint, dtype=np.float32),
        sample_gene=sample_gene,
        sample_key=sample_key,
        record_index=task.samples["record_index"].to_numpy(dtype=np.int64),
        y=task.y.astype(np.float64),
        targets=np.array(task.targets),
    )
    print(f"wrote {path} in {time.perf_counter() - started:.0f} s total")


if __name__ == "__main__":
    main()
