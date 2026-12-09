"""Cache any E. coli benchmark task and its reference genome context (all four tasks).

The generic form of ``prepare_growth_rate.py``: the same npz keys, for single-gene and
gene-pair tasks and any number of targets.

- ``context_genes``, ``chromosome``, ``rel_midpoint``: every protein-coding gene of the
  task's genome (BW25113, or MG1655 for Babu 2014), sorted; the model's gene tokens.
- ``sample_gene``: ``[n_samples, n_genes]`` rows of each sample's deleted gene(s) in
  ``context_genes`` (1 column for single-gene tasks, 2 for gene pairs).
- ``y`` ``[n_samples, n_targets]`` (``nan`` = not measured), ``targets``, ``sample_key``,
  ``record_index``: in task sample order (the pinned split file's order).
- ``split__<name>__train`` / ``split__<name>__val`` for every pinned split. Test
  indices are NOT stored; the test part is unlocked once at submission.

Usage (from the torchcell repo root, DATA_ROOT and TC_DATA_URL set):

    python .../prepare_task.py --dataset morphology --out <dir>
"""

from __future__ import annotations

import argparse
import os
import os.path as osp
import sys
import time

import numpy as np

from torchcell.tasks import load_task

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from tasks_ecoli import DATASETS  # noqa: E402


def main() -> None:
    """Load the task, build the context table, write ``<out>/<task>.prep.npz``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--out", required=True, help="directory for the prep npz")
    args = parser.parse_args()
    task_name = DATASETS[args.dataset]["task"]
    os.makedirs(args.out, exist_ok=True)

    started = time.perf_counter()
    task = load_task(task_name)
    print(f"load_task {task_name}: {len(task)} samples in {time.perf_counter() - started:.0f} s")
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
    genes = np.asarray(task.genes).astype(str)
    sample_gene = np.vectorize(row.__getitem__, otypes=[np.int64])(genes)
    sample_key = np.array(["|".join(g) for g in genes])

    split_arrays: dict[str, np.ndarray] = {}
    for name in task.split_names:
        split = task.split(name)
        split_arrays[f"split__{name}__train"] = np.asarray(split.train, dtype=np.int64)
        split_arrays[f"split__{name}__val"] = np.asarray(split.val, dtype=np.int64)
    y = np.asarray(task.y, dtype=np.float64)
    print(f"splits: {list(task.split_names)}")
    print(
        f"genes per sample {sample_gene.shape[1]}; targets {y.shape[1]}; "
        f"measured {np.isfinite(y).mean():.3f} of entries"
    )

    path = osp.join(args.out, f"{task_name}.prep.npz")
    np.savez(
        path,
        task=np.array(task_name),
        split_names=np.array(task.split_names),
        **split_arrays,
        assembly_set=np.array(task.spec.assembly_set),
        context_genes=np.array(context),
        chromosome=np.array(chromosome, dtype=np.int64),
        rel_midpoint=np.array(rel_midpoint, dtype=np.float32),
        sample_gene=sample_gene,
        sample_key=sample_key,
        record_index=task.samples["record_index"].to_numpy(dtype=np.int64),
        y=y,
        targets=np.array(task.targets),
    )
    print(f"wrote {path} in {time.perf_counter() - started:.0f} s total")


if __name__ == "__main__":
    main()
