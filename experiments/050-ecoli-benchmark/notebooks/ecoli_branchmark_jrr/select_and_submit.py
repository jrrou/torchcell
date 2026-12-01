"""Choose a run on validation, predict the test part once, write the submission files.

Follows the benchmark's training protocol
(https://torchcell-database.ncsa.illinois.edu/staging/benchmark/training-protocol/):

1. Among every finished run of the split (``<results>/<split>/*/run.json``), take the
   one with the highest validation Pearson. Nothing else enters the choice.
2. ``load_task`` and ``split.unlock_test(reason=...)``: the only place the test part
   is read, once, with a stated reason.
3. Predict validation and test with the chosen checkpoint and write
   ``predictions.csv`` (``record_id,split,target,prediction``) and ``metadata.json``.
   Test metrics are NOT computed here: the board scores the submission.

Then validate and submit (see the submit page):

    python -m torchcell.benchmark.validation predictions.csv --template template.csv
    tc-bench submit --dataset <board slug> --metadata metadata.json --predictions predictions.csv

Usage (from the torchcell repo root, DATA_ROOT and TC_DATA_URL set):

    python experiments/050-ecoli-benchmark/notebooks/ecoli_branchmark_jrr/select_and_submit.py \
        --results <results dir> --split seqid30_s0 --prep <prep npz> --emb-root <dir> \
        --code-url https://github.com/<you>/<repo>/tree/<commit>/... --out <submission dir>
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import os.path as osp
import re
import sys

import numpy as np
import torch

from torchcell.tasks import load_task

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from cell_model_growth_rate import (  # noqa: E402
    BOARD_SPLITS,
    TASK,
    GrowthRateCellModel,
)

ENCODING_NAMES = {
    "esm2": "ESM-2 650M protein embedding",
    "prot_t5": "ProtT5-XL protein embedding",
    "calm": "CaLM codon embedding",
    "codon_frequency": "codon frequency",
}


def board_target(name: str) -> str:
    """A target name the board accepts (``export_boards.board_target``)."""
    text = name
    if text.startswith("<") and text.endswith(">"):
        text = "mean_" + text[1:-1]
    text = text.replace("%", "pct_").replace("/", "_per_")
    return re.sub(r"[^A-Za-z0-9_.:|+\-]", "_", text)


def main() -> None:
    """Select on val, unlock test once, write predictions.csv and metadata.json."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results", required=True)
    p.add_argument("--split", default="seqid30_s0")
    p.add_argument("--prep", required=True)
    p.add_argument("--emb-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--code-url",
        required=True,
        help="the code at a fixed commit (the protocol requires it)",
    )
    p.add_argument("--method-name", default="TorchCell CellModel043 (whole-genome tokens)")
    p.add_argument(
        "--reason",
        default="final evaluation of the CellModel043 run chosen on validation",
    )
    args = p.parse_args()
    if args.split not in BOARD_SPLITS:
        print(f"note: {args.split} has no leaderboard; boards are {BOARD_SPLITS}")

    # ------------------------------------------------ 1. choose on validation only
    candidates = []
    for path in sorted(glob.glob(osp.join(args.results, args.split, "*", "run.json"))):
        with open(path) as f:
            info = json.load(f)
        candidates.append((info["val"]["pearson"], osp.dirname(path), info))
    candidates = [c for c in candidates if np.isfinite(c[0])]
    if not candidates:
        raise SystemExit(f"no finished run under {osp.join(args.results, args.split)}")
    candidates.sort(key=lambda c: c[0], reverse=True)
    val_pearson, run_dir, info = candidates[0]
    print(f"{len(candidates)} runs; chosen {info['run']} (val Pearson {val_pearson:.4f})")

    # ------------------------------------------------ 2. the task and its test part
    task = load_task(TASK)
    prep = np.load(args.prep)
    record_index = task.samples["record_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(record_index, prep["record_index"]):
        raise ValueError("prep samples differ from load_task's; rerun prepare")
    split = task.split(args.split)
    val_idx = np.asarray(split.val, dtype=np.int64)
    if not np.array_equal(val_idx, prep[f"split__{args.split}__val"]):
        raise ValueError("prep validation indices differ from task.split's")
    test_idx = np.asarray(split.unlock_test(reason=args.reason), dtype=np.int64)

    # ------------------------------------------------ 3. predict and write
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hp = info["hyperparameters"]
    cm = GrowthRateCellModel(hp, prep, args.emb_root, device)
    cm.model.load_state_dict(
        torch.load(osp.join(run_dir, "best_model.pt"), map_location=device)
    )
    mu, sd = info["label_mean"], info["label_std"]
    preds = {"val": cm.predict(val_idx, mu, sd), "test": cm.predict(test_idx, mu, sd)}
    for part, values in preds.items():
        if np.allclose(values, values[0]):
            raise ValueError(f"{part} predictions are constant; the board rejects them")

    target = board_target(task.targets[0])
    out = osp.join(args.out, args.split)
    os.makedirs(out, exist_ok=True)
    with open(osp.join(out, "predictions.csv"), "w", newline="", encoding="utf-8") as h:
        writer = csv.writer(h)
        writer.writerow(["record_id", "split", "target", "prediction"])
        for part, idx in (("val", val_idx), ("test", test_idx)):
            for i, value in zip(idx, preds[part], strict=True):
                writer.writerow([str(record_index[i]), part, target, repr(float(value))])

    encoding = " + ".join(ENCODING_NAMES.get(e, e) for e in info["encoders"])
    metadata = {
        "method_name": args.method_name,
        "description": (
            "TorchCell CellModel043: every protein-coding BW25113 gene is a token "
            f"({encoding}, summed after projection, plus chromosome position); CLS + "
            f"gene tokens through {hp['num_layers']} transformer layers (no graph "
            "masks); the deleted gene enters as one deletion mark through the mark "
            "operator; the record head reads [h_CLS ; z_S]. Trained as the yeast 043 "
            "trainer (fixed epochs, no early stopping); checkpoint at minimum validation "
            "loss, run chosen on validation Pearson; test never used for any choice."
        ),
        "model_family": "transformer (TorchCell CellModel043)",
        "encoding": f"whole-genome gene tokens: {encoding}; deleted gene as a mark",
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
    with open(osp.join(out, "selection.json"), "w", encoding="utf-8") as h:
        json.dump(
            {
                "split": args.split,
                "chosen_run": info["run"],
                "rule": "highest validation Pearson among finished runs",
                "candidates": [
                    {"run": c[2]["run"], "val_pearson": c[0]} for c in candidates
                ],
                "test_unlock_reason": args.reason,
                "n_val": len(val_idx),
                "n_test": len(test_idx),
            },
            h,
            indent=2,
        )
    print(f"wrote {out}/predictions.csv, metadata.json, selection.json")
    print(f"board slug: {TASK}-{args.split.rsplit('_s', 1)[0]}-s0" if args.split in BOARD_SPLITS else "")


if __name__ == "__main__":
    main()
