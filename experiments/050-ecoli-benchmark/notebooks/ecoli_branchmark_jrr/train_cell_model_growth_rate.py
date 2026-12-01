"""Train the TorchCell cell model (CellModel043) on one split of the E. coli growth-rate task.

The benchmark's training protocol: fit on ``split.train``, choose everything on
``split.val``. This script never sees the test part: the prep npz holds only the train
and validation indices of each split (``prepare_growth_rate.py``). Within a run the
checkpoint is chosen by validation Pearson (early stopping); across runs
(hyperparameters, seeds) ``select_and_submit.py`` chooses by validation Pearson too.
The model itself is described in ``cell_model_growth_rate.py``.

Writes ``<out>/<split>/<run>/``: ``best_model.pt``, ``run.json`` (hyperparameters, label
normalization, validation metrics of the chosen checkpoint), ``history.csv`` and
``predictions_val.csv``.

Usage (from the torchcell repo root):

    python experiments/050-ecoli-benchmark/notebooks/ecoli_branchmark_jrr/train_cell_model_growth_rate.py \
        --prep <dir>/ecoli-growth-rate-campos2018.prep.npz \
        --emb-root $DATA_ROOT/data/torchcell/experiments/050-ecoli-benchmark/embeddings \
        --split seqid30_s0 --seed 0 --run d144_l4_lr1e-4_s0 --out <results dir>
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from cell_model_growth_rate import TASK, GrowthRateCellModel, score  # noqa: E402


def main() -> None:
    """Train on train, choose the checkpoint on val."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--prep", required=True)
    p.add_argument("--emb-root", required=True)
    p.add_argument("--encoders", default="esm2,prot_t5,calm,codon_frequency")
    p.add_argument("--split", default="seqid30_s0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run", default=None, help="run folder name; default seed<k>")
    p.add_argument("--out", required=True)
    p.add_argument("--hidden-dim", type=int, default=144)
    p.add_argument("--num-heads", type=int, default=9)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--token-dropout", type=float, default=0.0)
    p.add_argument("--loss", choices=("mse", "hlgauss", "pinball"), default="mse")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--query-chunk", type=int, default=None)
    p.add_argument("--no-amp", action="store_true", help="disable bf16 autocast")
    p.add_argument(
        "--max-minutes",
        type=float,
        default=50.0,
        help="stop training after this many minutes (fits a 1 h interactive job)",
    )
    args = p.parse_args()
    hp = vars(args)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = args.run or f"seed{args.seed}"
    out_dir = osp.join(args.out, args.split, run)
    os.makedirs(out_dir, exist_ok=True)

    prep = np.load(args.prep)
    if args.split not in prep["split_names"].astype(str):
        raise ValueError(f"no split {args.split!r}; have {list(prep['split_names'])}")
    train_idx = prep[f"split__{args.split}__train"]
    val_idx = prep[f"split__{args.split}__val"]
    y = prep["y"][:, 0]
    print(f"{TASK} {args.split}: train {len(train_idx)}, val {len(val_idx)}")

    # label normalization from the training part only
    mu, sd = float(y[train_idx].mean()), float(y[train_idx].std())
    z = torch.tensor((y - mu) / sd, dtype=torch.float32)

    cm = GrowthRateCellModel(hp, prep, args.emb_root, device)
    model = cm.model
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    rng = np.random.default_rng(args.seed)
    best = {"val_pearson": -np.inf, "epoch": -1}
    best_path = osp.join(out_dir, "best_model.pt")
    history = []
    started = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(train_idx)
        total, count = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            idx = order[i : i + args.batch_size]
            pred = cm.forward(idx).float()
            elem, measured = cm.loss_fn.elementwise(pred, z[idx].to(device))
            loss = elem.sum() / measured.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss) * len(idx)
            count += len(idx)
        val = score(y[val_idx], cm.predict(val_idx, mu, sd))
        minutes = (time.perf_counter() - started) / 60
        row = {"epoch": epoch, "train_loss": total / count, "minutes": minutes}
        row.update({f"val_{k}": v for k, v in val.items()})
        history.append(row)
        print(
            f"epoch {epoch:3d} loss {row['train_loss']:.4f} "
            f"val pearson {val['pearson']:.4f} spearman {val['spearman']:.4f} "
            f"r2 {val['r2']:.4f} ({minutes:.1f} min)",
            flush=True,
        )
        if np.isfinite(val["pearson"]) and val["pearson"] > best["val_pearson"]:
            best = {"val_pearson": val["pearson"], "epoch": epoch}
            torch.save(model.state_dict(), best_path)
        if epoch - best["epoch"] >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs")
            break
        if minutes >= args.max_minutes:
            print(f"time limit {args.max_minutes} min reached at epoch {epoch}")
            break
    pd.DataFrame(history).to_csv(osp.join(out_dir, "history.csv"), index=False)
    if best["epoch"] < 0:
        raise RuntimeError("validation Pearson was never finite; no checkpoint saved")

    model.load_state_dict(torch.load(best_path, map_location=device))
    val_pred = cm.predict(val_idx, mu, sd)
    run_info = {
        "task": TASK,
        "split": args.split,
        "run": run,
        "model": "CellModel043",
        "encoders": cm.encoders,
        "n_params": cm.n_params,
        "hyperparameters": hp,
        "label_mean": mu,
        "label_std": sd,
        "selected_epoch": best["epoch"],
        "epochs_run": len(history),
        "selection_rule": "checkpoint with the highest validation Pearson",
        "val": score(y[val_idx], val_pred),
    }
    pd.DataFrame(
        {
            "sample": val_idx,
            "gene": prep["sample_key"][val_idx],
            "y": y[val_idx],
            "pred": val_pred,
        }
    ).to_csv(osp.join(out_dir, "predictions_val.csv"), index=False)
    with open(osp.join(out_dir, "run.json"), "w") as f:
        json.dump(run_info, f, indent=2)
    print(json.dumps({"selected_epoch": best["epoch"], "val": run_info["val"]}, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
