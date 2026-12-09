"""Train the TorchCell cell model (CellModel043) on one split of any E. coli task.

The generic form of ``train_cell_model_growth_rate.py`` (same recipe, same outputs):
the task comes from the prep npz (``prepare_task.py``), labels may have several targets
and missing entries, and records may delete one or two genes (``cell_model_ecoli.py``).
Each target is standardized with its own training mean and sd; the loss is averaged over
measured entries; validation metrics are each metric per target, then the mean over
targets (``BenchmarkTask.score``).

Training matches the yeast 043 trainer
(``experiments/043-expression-proteome-morphology/scripts/train_043.py`` and
``conf/train_043_default.yaml``): AdamW, lr 3e-4 with 500 linear warmup steps then
constant, weight decay 1e-8, gradient clipping at norm 10, batch 16, HL-Gauss loss
(32 bins over [-4, 4] z, sigma 0.75 bins), a FIXED number of epochs (50) with NO early
stopping. Validation is evaluated every epoch; ``best_model.pt`` is the checkpoint at the
minimum validation loss so far (the 043 ``best.pt``) and ``last_model.pt`` the last
epoch. The 043 registered window (mean over the last 20% of epochs) is recorded too.

The benchmark's training protocol: fit on ``split.train``, choose everything on
``split.val``. This script never sees the test part: the prep npz holds only the train
and validation indices of each split (``prepare_growth_rate.py``). Across runs
(hyperparameters, seeds) ``select_and_submit.py`` chooses by the validation Pearson of
each run's ``best_model.pt``. The model itself is described in
``cell_model_growth_rate.py``.

Writes ``<out>/<split>/<run>/``: ``best_model.pt``, ``last_model.pt``, ``run.json``
(hyperparameters, label normalization, validation metrics of ``best_model.pt``, the
registered-window means), ``history.csv`` and ``predictions_val.csv``.

Usage (from the torchcell repo root):

    python experiments/050-ecoli-benchmark/notebooks/ecoli_branchmark_jrr/train_cell_model.py \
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
from cell_model_ecoli import EcoliCellModel, score  # noqa: E402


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
    # optimization: the 043 defaults (OptimConfig, BudgetConfig, conf/loss/hlgauss.yaml)
    p.add_argument("--loss", choices=("mse", "hlgauss", "pinball"), default="hlgauss")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-8)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--clip-grad-norm", type=float, default=10.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--window-start-frac", type=float, default=0.8)
    p.add_argument("--query-chunk", type=int, default=None)
    p.add_argument("--no-amp", action="store_true", help="disable bf16 autocast")
    p.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="wall-clock guard: stop after this many minutes and record the run as "
        "cut (043's time budget); None = always run every epoch",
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
    task_name = str(prep["task"])
    y = prep["y"]  # [n, n_targets], nan = not measured
    print(
        f"{task_name} {args.split}: train {len(train_idx)}, val {len(val_idx)}, "
        f"{y.shape[1]} target(s)"
    )

    # label normalization from the training part only, per target over measured values;
    # a target that does not vary in training keeps sd 1
    mu = np.nanmean(y[train_idx], axis=0)
    sd = np.nanstd(y[train_idx], axis=0)
    if not np.all(np.isfinite(mu)):
        raise ValueError(f"{int((~np.isfinite(mu)).sum())} targets unmeasured in train")
    sd = np.where(sd > 0, sd, 1.0)
    z = torch.tensor((y - mu) / sd, dtype=torch.float32)

    cm = EcoliCellModel(hp, prep, args.emb_root, device)
    model = cm.model
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    def lr_at(step: int) -> float:
        """043 schedule: linear warmup, then constant (train_043.py ``lr_at``)."""
        if args.warmup_steps and step < args.warmup_steps:
            return args.lr * (step + 1) / args.warmup_steps
        return args.lr

    @torch.no_grad()
    def val_loss() -> float:
        """Mean training objective on the validation records (043's val/loss)."""
        model.eval()
        total_loss, total_n = 0.0, 0.0
        for i in range(0, len(val_idx), 128):
            idx = val_idx[i : i + 128]
            elem, measured = cm.loss_fn.elementwise(
                cm.forward(idx).float(), z[idx].to(device)
            )
            total_loss += float(elem.sum())
            total_n += float(measured.sum())
        return total_loss / max(total_n, 1.0)

    rng = np.random.default_rng(args.seed)
    best = {"val_loss": np.inf, "epoch": -1}
    best_path = osp.join(out_dir, "best_model.pt")
    last_path = osp.join(out_dir, "last_model.pt")
    history = []
    cut = False
    step = 0
    started = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(train_idx)
        total, count = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            idx = order[i : i + args.batch_size]
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            pred = cm.forward(idx).float()
            elem, measured = cm.loss_fn.elementwise(pred, z[idx].to(device))
            loss = elem.sum() / measured.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.clip_grad_norm
            )
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite gradient norm at step {step}")
            opt.step()
            step += 1
            total += float(loss.detach()) * len(idx)
            count += len(idx)
        vloss = val_loss()
        val = score(y[val_idx], cm.predict(val_idx, mu, sd))
        minutes = (time.perf_counter() - started) / 60
        row = {
            "epoch": epoch,
            "step": step,
            "lr": lr_at(step - 1),
            "train_loss": total / count,
            "val_loss": vloss,
            "minutes": minutes,
        }
        row.update({f"val_{k}": v for k, v in val.items()})
        history.append(row)
        print(
            f"epoch {epoch:3d} loss {row['train_loss']:.4f} val_loss {vloss:.4f} "
            f"val pearson {val['pearson']:.4f} spearman {val['spearman']:.4f} "
            f"r2 {val['r2']:.4f} ({minutes:.1f} min)",
            flush=True,
        )
        torch.save(model.state_dict(), last_path)
        if vloss < best["val_loss"]:  # 043 best.pt: minimum val/loss, no early stopping
            best = {"val_loss": vloss, "epoch": epoch}
            torch.save(model.state_dict(), best_path)
        if args.max_minutes is not None and minutes >= args.max_minutes:
            print(f"CUT: time guard {args.max_minutes} min reached after epoch {epoch}")
            cut = True
            break
    hist = pd.DataFrame(history)
    hist.to_csv(osp.join(out_dir, "history.csv"), index=False)

    # 043 registered window over the planned epochs: mean of the last 20% (epochs
    # start..end-1); a run cut before the window ends reports only the epochs it reached
    w_start = int(round(args.window_start_frac * args.epochs))
    window = hist[hist["epoch"] >= w_start]
    window_means = {
        c: float(window[c].mean()) for c in hist.columns if c.startswith("val_")
    }

    model.load_state_dict(torch.load(best_path, map_location=device))
    val_pred = cm.predict(val_idx, mu, sd)
    run_info = {
        "task": task_name,
        "split": args.split,
        "run": run,
        "model": "CellModel043",
        "encoders": cm.encoders,
        "n_params": cm.n_params,
        "hyperparameters": hp,
        "label_mean": mu.tolist() if len(mu) <= 100 else "label_norm.npz",
        "label_std": sd.tolist() if len(sd) <= 100 else "label_norm.npz",
        "selected_epoch": best["epoch"],
        "epochs_run": len(history),
        "epochs_planned": args.epochs,
        "cut_by_time_guard": cut,
        "steps": step,
        "selection_rule": "best_model.pt = minimum validation loss (043 best.pt)",
        "val": score(y[val_idx], val_pred),
        "val_loss": best["val_loss"],
        "registered_window": {
            "epochs": [w_start, args.epochs - 1],
            "epochs_reached": int(len(window)),
            "means": window_means,
        },
    }
    np.savez(osp.join(out_dir, "label_norm.npz"), mean=mu, std=sd)
    if y.shape[1] <= 100:
        cols = {"sample": val_idx, "gene": prep["sample_key"][val_idx]}
        for j, name in enumerate(prep["targets"].astype(str)):
            cols[f"y:{name}"] = y[val_idx, j]
            cols[f"pred:{name}"] = val_pred[:, j]
        pd.DataFrame(cols).to_csv(osp.join(out_dir, "predictions_val.csv"), index=False)
    else:  # metabolome: 7,534 targets, a compressed array instead of a csv
        np.savez_compressed(
            osp.join(out_dir, "predictions_val.npz"),
            sample=val_idx,
            y=y[val_idx],
            pred=val_pred.astype(np.float32),
        )
    with open(osp.join(out_dir, "run.json"), "w") as f:
        json.dump(run_info, f, indent=2)
    print(json.dumps({"selected_epoch": best["epoch"], "val": run_info["val"]}, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
