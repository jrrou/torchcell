"""Shared pieces: the TorchCell cell model (CellModel043) on the E. coli growth-rate task.

How the benchmark maps onto the model (torchcell/models/cell_model_043.py):

- Context: ONE reference context, the BW25113 genome. Every protein-coding gene is a
  token: the frozen per-gene embeddings of each encoder (ESM-2, ProtT5, codon
  frequency and CaLM by default) are LayerNormed, projected and summed,
  plus the position term (replicon, Fourier midpoint, copy number 1).
- Trunk: CLS + gene tokens through the graph-regularized transformer layers. No E. coli
  gene-gene graphs exist in torchcell, so no head is masked (``mask_layers=()``).
- Perturbation: each sample is a single-gene Keio deletion, one mark per record
  (change type ``deletion``, gene copy 0). The mark operator lets every gene token and
  the CLS attend to the mark.
- Readout: the record-level head over ``[h_CLS ; z_S ; t]`` predicts the growth rate in
  z units of the training split (one dataset, one environment, one phenotype class).
"""

from __future__ import annotations

import os.path as osp
from typing import Any

import numpy as np
import torch

from torchcell.models.cell_model_043 import (
    Batch043,
    CellModel043,
    CellModel043Config,
    ContextInputs,
    MarkInputs,
    ReadoutLoss043,
)
from torchcell.models.genotype_tokens_043 import CHANGE_TYPE_INDEX, ChangeType
from torchcell.tasks.task import regression_metrics

TASK = "ecoli-growth-rate-campos2018"
#: The E. coli chromosome uses row 1 of the model's 17-row replicon table.
CHROMOSOME_ROW = 1
#: The splits that have a leaderboard (seed 0 of each family).
BOARD_SPLITS = ("random_s0", "seqid30_s0", "seqid50_s0", "position_s0")


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """The benchmark's metrics (the same as ``BenchmarkTask.score``)."""
    metrics = regression_metrics(y_true.reshape(-1, 1), y_pred.reshape(-1, 1))
    return {k: float(np.nanmean(v)) for k, v in metrics.items()}


def load_tables(
    emb_root: str, encoders: list[str], assembly_set: str, context: np.ndarray
) -> list[torch.Tensor]:
    """One ``[G, dim]`` fp16 table per encoder, rows in context-gene order,
    standardized per column (the codon-frequency columns have very different scales).
    """
    tables = []
    for enc in encoders:
        path = osp.join(emb_root, enc, f"{assembly_set}.npz")
        stored = np.load(path)
        row = {g: i for i, g in enumerate(stored["genes"].astype(str))}
        missing = [g for g in context if g not in row]
        if missing:
            raise KeyError(f"{enc}: {len(missing)} context genes have no vector in {path}")
        x = torch.from_numpy(
            np.asarray(stored["x"][[row[g] for g in context]], dtype=np.float32)
        )
        x = (x - x.mean(0)) / x.std(0).clamp_min(1e-6)
        tables.append(x.to(torch.float16))
        print(f"encoder {enc}: {tuple(x.shape)} from {path}")
    return tables


class GrowthRateCellModel:
    """CellModel043 plus the batch builder for single-deletion records."""

    def __init__(
        self,
        hp: dict[str, Any],
        prep: Any,
        emb_root: str,
        device: torch.device,
    ) -> None:
        """``hp`` holds the model hyperparameters (the trainer's arguments)."""
        self.device = device
        self.amp = device.type == "cuda" and not hp["no_amp"]
        context = prep["context_genes"].astype(str)
        G = len(context)
        self.encoders = [e for e in hp["encoders"].split(",") if e]
        tables = load_tables(emb_root, self.encoders, str(prep["assembly_set"]), context)
        dims = [int(t.shape[1]) for t in tables]
        E = len(tables)
        replicons = sorted(set(prep["chromosome"].tolist()))
        if len(replicons) != 1:
            raise ValueError(f"expected one replicon, got {replicons}")
        rel_mid = torch.from_numpy(prep["rel_midpoint"].astype(np.float32))
        self.config = CellModel043Config(
            hidden_dim=hp["hidden_dim"],
            num_heads=hp["num_heads"],
            num_layers=hp["num_layers"],
            dropout=hp["dropout"],
            token_dropout=hp["token_dropout"],
            mask_layers=(),
            n_parents=1,
            n_datasets=1,
            n_envs=1,
            exp_type_classes=("GrowthRatePhenotype",),
            exp_type_mode="flat",
            loss=hp["loss"],
            attention_query_chunk=hp["query_chunk"],
        )
        self.model = CellModel043(
            self.config,
            tables,
            torch.full((G,), CHROMOSOME_ROW, dtype=torch.long),
            rel_mid,
            head_mask=None,
            encoder_dims=dims,
        ).to(device)
        self.loss_fn = ReadoutLoss043(self.config).to(device)
        self.n_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        print(f"CellModel043: {self.n_params:,} trainable parameters, encoders {dims}")

        ctx = ContextInputs(
            key_rows=torch.arange(G).view(1, G, 1).expand(1, G, E).contiguous(),
            key_gap=torch.zeros(1, G, E, dtype=torch.long),
            chrom_copy=torch.ones(1, G),
            gene_copy=torch.ones(1, G),
            position_gap=torch.zeros(1, G, dtype=torch.long),
        )
        self.contexts = ContextInputs(
            **{k: v.to(device) for k, v in ctx.__dict__.items()}
        )
        self.E = E
        self.deletion = CHANGE_TYPE_INDEX[ChangeType.deletion]
        self.sample_gene = torch.from_numpy(prep["sample_gene"]).to(device)
        self.rel_mid = rel_mid.to(device)
        self.no_gene_rows = torch.zeros(0, dtype=torch.long, device=device)

    def batch(self, idx: np.ndarray) -> Batch043:
        """One deletion mark per record, all records in the single context."""
        d, B, E = self.device, len(idx), self.E
        g = self.sample_gene[torch.from_numpy(idx).to(d)].view(B, 1)
        zeros_l = torch.zeros(B, 1, dtype=torch.long, device=d)
        marks = MarkInputs(
            valid=torch.ones(B, 1, dtype=torch.bool, device=d),
            on_graph=torch.ones(B, 1, dtype=torch.bool, device=d),
            gene=g,
            change=torch.full((B, 1), self.deletion, dtype=torch.long, device=d),
            parent=zeros_l,
            key_rows=g.unsqueeze(-1).expand(B, 1, E).contiguous(),
            key_gap=torch.zeros(B, 1, E, dtype=torch.long, device=d),
            replicon=torch.full((B, 1), CHROMOSOME_ROW, dtype=torch.long, device=d),
            rel_midpoint=self.rel_mid[g],
            chrom_copy=torch.ones(B, 1, device=d),
            gene_copy=torch.zeros(B, 1, device=d),
            position_gap=zeros_l,
        )
        zeros_b = torch.zeros(B, dtype=torch.long, device=d)
        return Batch043(
            contexts=self.contexts,
            record_context=zeros_b,
            marks=marks,
            dataset_ids=zeros_b,
            exp_type_ids=zeros_b,
            env_ids=zeros_b,
        )

    def forward(self, idx: np.ndarray) -> torch.Tensor:
        """Raw head output for the records ``idx``."""
        rows = torch.arange(len(idx), device=self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            return self.model(self.batch(idx), self.no_gene_rows, rows).record

    @torch.no_grad()
    def predict(self, idx: np.ndarray, mu: float, sd: float) -> np.ndarray:
        """Point predictions in the label's own units."""
        self.model.eval()
        outs = [
            self.loss_fn.point(self.forward(idx[i : i + 128]).float()).cpu()
            for i in range(0, len(idx), 128)
        ]
        return torch.cat(outs).numpy() * sd + mu
