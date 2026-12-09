"""Choose a run on validation, predict the test part once, fill one board's template.

The task-general form of ``select_and_submit.py`` (growth rate only): any task in
``tasks_ecoli.DATASETS`` that has a board, with the model of ``cell_model_ecoli.py``.
Follows the benchmark's training protocol
(https://torchcell-database.ncsa.illinois.edu/staging/benchmark/training-protocol/):

1. Among every finished run of the split (``<results>/<dataset>/<split>/*/run.json``),
   take the one with the highest validation Pearson. Nothing else enters the choice.
2. ``load_task`` and ``split.unlock_test(reason=...)``: the only place the test part
   is read, once, with a stated reason.
3. Predict validation and test with the chosen ``best_model.pt`` and fill the board's
   template (``tc-bench template <slug>``, sha256-checked when downloaded): exactly the
   ``record_id,split,target`` rows the board grades, each with a prediction. Test
   metrics are NOT computed here: the board scores the submission.

Writes ``<out>/<slug>/``: ``predictions.csv``, ``metadata.json``, ``selection.json``.

    python experiments/050-ecoli-benchmark/notebooks/ecoli_branchmark_jrr/select_and_submit_task.py \
        --dataset morphology --split seqid30_s0 --results <results dir> \
        --prep-dir <prep dir> --emb-root <dir> --templates <dir of <slug>.csv> \
        --code-url https://github.com/<you>/<repo>/tree/<commit>/... --out <submission dir>
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import os.path as osp
import sys

import numpy as np
import torch

from torchcell.tasks import load_task

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from cell_model_ecoli import EcoliCellModel  # noqa: E402
from cell_model_growth_rate import GrowthRateCellModel  # noqa: E402
from select_and_submit import ENCODING_NAMES, board_target  # noqa: E402
from tasks_ecoli import DATASETS  # noqa: E402

BOARD_TASKS = ("growth_rate", "morphology", "gene_interaction")
# The growth-rate runs were trained by train_cell_model_growth_rate.py (1-D sample_gene
# prep, scalar label normalization); the others by train_cell_model.py. Each checkpoint
# is loaded into the class it was trained with.
MODEL_CLASS = {
    "growth_rate": GrowthRateCellModel,
    "morphology": EcoliCellModel,
    "gene_interaction": EcoliCellModel,
}


def board_slug(task: str, split: str) -> str:
    """``<task>-<family>-s0``, the slug the service lists for a seed-0 split."""
    family = split.rsplit("_s", 1)[0]
    return f"{task}-{family.replace('_', '-')}-s0"


def main() -> None:
    """Select on val, unlock test once, fill the template, write the metadata."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", required=True, choices=BOARD_TASKS)
    p.add_argument("--split", required=True)
    p.add_argument("--results", required=True, help="the folder holding <dataset>/")
    p.add_argument("--prep-dir", required=True)
    p.add_argument("--emb-root", required=True)
    p.add_argument("--templates", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--code-url", required=True)
    p.add_argument(
        "--method-name", default="TorchCell CellModel043 (whole-genome tokens)"
    )
    p.add_argument(
        "--reason",
        default="final evaluation of the CellModel043 run chosen on validation",
    )
    args = p.parse_args()
    spec = DATASETS[args.dataset]
    if args.split not in spec["splits"]:
        raise SystemExit(f"{args.split} is not a board split of {args.dataset}")
    task_name = spec["task"]
    slug = board_slug(task_name, args.split)

    # ------------------------------------------------ 1. choose on validation only
    pattern = osp.join(args.results, args.dataset, args.split, "*", "run.json")
    candidates = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            info = json.load(f)
        candidates.append((info["val"]["pearson"], osp.dirname(path), info))
    candidates = [c for c in candidates if np.isfinite(c[0])]
    if not candidates:
        raise SystemExit(f"no finished run matches {pattern}")
    candidates.sort(key=lambda c: c[0], reverse=True)
    val_pearson, run_dir, info = candidates[0]
    print(f"{slug}: {len(candidates)} runs; chosen {info['run']} (val Pearson {val_pearson:.4f})")

    # ------------------------------------------------ 2. the task and its test part
    task = load_task(task_name)
    prep = np.load(osp.join(args.prep_dir, f"{task_name}.prep.npz"))
    record_index = task.samples["record_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(record_index, prep["record_index"]):
        raise ValueError("prep samples differ from load_task's; rerun prepare")
    split = task.split(args.split)
    val_idx = np.asarray(split.val, dtype=np.int64)
    if not np.array_equal(val_idx, prep[f"split__{args.split}__val"]):
        raise ValueError("prep validation indices differ from task.split's")
    test_idx = np.asarray(split.unlock_test(reason=args.reason), dtype=np.int64)

    # ------------------------------------------------ 3. predict
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hp = info["hyperparameters"]
    cm = MODEL_CLASS[args.dataset](hp, prep, args.emb_root, device)
    cm.model.load_state_dict(
        torch.load(osp.join(run_dir, "best_model.pt"), map_location=device)
    )
    mu = np.asarray(info["label_mean"], dtype=np.float64)
    sd = np.asarray(info["label_std"], dtype=np.float64)
    parts = {"val": val_idx, "test": test_idx}
    preds = {
        part: cm.predict(idx, mu, sd).reshape(len(idx), -1)
        for part, idx in parts.items()
    }

    # ------------------------------------------------ 4. fill the template
    targets = [board_target(t) for t in task.targets]
    if len(targets) != preds["val"].shape[1]:
        raise ValueError(f"{len(targets)} task targets, {preds['val'].shape[1]} predicted")
    if len(set(targets)) != len(targets):
        raise ValueError("two targets map to one board name")
    column = {t: j for j, t in enumerate(targets)}
    position = {
        part: {int(record_index[i]): row for row, i in enumerate(idx)}
        for part, idx in parts.items()
    }
    with open(osp.join(args.templates, f"{slug}.csv"), encoding="utf-8") as h:
        template = list(csv.DictReader(h))
    rows, seen = [], {"val": set(), "test": set()}
    for r in template:
        part, rid, target = r["split"], int(r["record_id"]), r["target"]
        if rid not in position[part]:
            raise ValueError(f"template {part} record {rid} is not in {args.split} {part}")
        seen[part].add(rid)
        value = float(preds[part][position[part][rid], column[target]])
        if not np.isfinite(value):
            raise ValueError(f"non-finite prediction for {part} {rid} {target}")
        rows.append((r["record_id"], part, target, repr(value)))
    for part in parts:
        missing = set(position[part]) - seen[part]
        if missing:
            print(f"{slug}: {len(missing)} {part} records have no row in the template (no measured label)")
    for part in parts:
        for target in sorted({t for _, s, t, _ in rows if s == part}):
            values = {v for _, s, t, v in rows if s == part and t == target}
            if len(values) == 1:
                raise ValueError(f"{part} {target} predictions are constant; the board rejects them")

    out = osp.join(args.out, slug)
    os.makedirs(out, exist_ok=True)
    with open(osp.join(out, "predictions.csv"), "w", newline="", encoding="utf-8") as h:
        writer = csv.writer(h)
        writer.writerow(["record_id", "split", "target", "prediction"])
        writer.writerows(rows)

    encoding = " + ".join(ENCODING_NAMES.get(e, e) for e in info["encoders"])
    marks = (
        "each deleted gene of the pair enters as one deletion mark"
        if args.dataset == "gene_interaction"
        else "the deleted gene enters as one deletion mark"
    )
    metadata = {
        "method_name": args.method_name,
        "description": (
            "TorchCell CellModel043: every protein-coding BW25113 gene is a token "
            f"({encoding}, summed after projection, plus chromosome position); CLS + "
            f"gene tokens through {hp['num_layers']} transformer layers (no graph "
            f"masks); {marks} through the mark operator; the record head reads "
            "[h_CLS ; z_S]. Trained as the yeast 043 trainer (fixed epochs, no early "
            "stopping); checkpoint at minimum validation loss, run chosen on "
            "validation Pearson; test never used for any choice."
        ),
        "model_family": "transformer (TorchCell CellModel043)",
        # ShortText on the board: at most 120 characters.
        "encoding": "whole-genome gene tokens (ESM-2 + ProtT5 + CaLM + codon frequency); deletions as marks",
        "code_url": args.code_url,
        "data_scope": "split_only",
        "data_description": (
            "Training split labels only. Frozen pretrained sequence encoders and the "
            "BW25113 reference genome, which the protocol does not count as data."
        ),
        "hyperparameters": {
            k: hp[k]
            for k in (
                "encoders", "hidden_dim", "num_heads", "num_layers", "dropout",
                "token_dropout", "loss", "lr", "weight_decay", "warmup_steps",
                "clip_grad_norm", "batch_size", "epochs", "seed",
            )
        }
        | {
            "checkpoint": "minimum validation loss (best_model.pt)",
            "selected_epoch": info["selected_epoch"],
            "epochs_run": info["epochs_run"],
            "n_params": info["n_params"],
        },
    }
    with open(osp.join(out, "metadata.json"), "w", encoding="utf-8") as h:
        json.dump(metadata, h, indent=2)
        h.write("\n")
    with open(osp.join(out, "selection.json"), "w", encoding="utf-8") as h:
        json.dump(
            {
                "slug": slug,
                "dataset": args.dataset,
                "split": args.split,
                "chosen_run": info["run"],
                "chosen_val_pearson": val_pearson,
                "rule": "highest validation Pearson among finished runs",
                "candidates": [
                    {"run": c[2]["run"], "val_pearson": c[0]} for c in candidates
                ],
                "test_unlock_reason": args.reason,
                "n_val": len(val_idx),
                "n_test": len(test_idx),
                "n_rows": len(rows),
            },
            h,
            indent=2,
        )
        h.write("\n")
    print(f"{slug}: wrote {len(rows):,} rows to {out}/predictions.csv")


if __name__ == "__main__":
    main()
