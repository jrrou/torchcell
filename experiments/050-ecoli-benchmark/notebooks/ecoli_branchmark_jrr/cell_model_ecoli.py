"""The TorchCell cell model (CellModel043) on any of the four E. coli tasks.

The generic form of ``cell_model_growth_rate.py``. Same context, trunk, marks and
training recipe; it differs only where the tasks differ:

- Gene pairs (Babu 2014): two deletion marks per record instead of one. The record head
  reads ``z_S``, the mean of the marks' keys, as in the yeast 043 multi-mark records.
- Several targets (morphology: 15, metabolome: 7,534): CellModel043's record head gives
  one value per record, and the yeast 043 trainer has no record-level multi-output head
  (its morphology is a probe). For ``n_targets > 1`` a multi-output head of the same form
  (``GlobalScalarReadout`` over ``[h_CLS ; z_S ; t]``, two-layer MLP) outputs
  ``n_targets x n_bins`` logits. It is registered on the model as
  ``multi_record_head`` so it is trained, saved and loaded with it. With one target the
  model's own record head is used, exactly as in ``cell_model_growth_rate.py``.
- Missing labels (``nan``) are masked out of the loss by ``ReadoutLoss043``.
"""

from __future__ import annotations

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
from torchcell.models.readout_heads_043 import (
    GlobalScalarReadout,
    GlobalScalarReadoutConfig,
)
from torchcell.tasks.task import regression_metrics

import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from cell_model_growth_rate import CHROMOSOME_ROW, load_tables  # noqa: E402


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """The benchmark's metrics: each metric per target, then the mean over targets
    (``BenchmarkTask.score``)."""
    metrics = regression_metrics(y_true, y_pred)
    return {k: float(np.nanmean(v)) for k, v in metrics.items()}


class EcoliCellModel:
    """CellModel043 plus the batch builder for single-gene and gene-pair deletions."""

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
        self.n_targets = int(prep["y"].shape[1])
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
            exp_type_classes=("Phenotype",),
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
        )
        self.param_dim = self.config.param_dim
        if self.n_targets > 1:
            self.model.multi_record_head = GlobalScalarReadout(
                GlobalScalarReadoutConfig(
                    hidden_dim=self.config.hidden_dim,
                    token_dim=self.config.token_dim,
                    head_hidden=max(self.config.head_hidden, 1),
                    param_dim=self.n_targets * self.param_dim,
                    dropout=self.config.dropout,
                    use_pert_summary=True,
                )
            )
        self.model.to(device)
        self.loss_fn = ReadoutLoss043(self.config).to(device)
        self.n_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        print(
            f"CellModel043: {self.n_params:,} trainable parameters, encoders {dims}, "
            f"{self.n_targets} target(s), {prep['sample_gene'].shape[1]} mark(s)/record"
        )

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
        sample_gene = prep["sample_gene"]
        self.sample_gene = torch.from_numpy(sample_gene.reshape(len(sample_gene), -1)).to(device)
        self.rel_mid = rel_mid.to(device)
        self.no_rows = torch.zeros(0, dtype=torch.long, device=device)

    def batch(self, idx: np.ndarray) -> Batch043:
        """One deletion mark per deleted gene, all records in the single context."""
        d, B, E = self.device, len(idx), self.E
        g = self.sample_gene[torch.from_numpy(idx).to(d)]  # [B, M]
        M = g.shape[1]
        zeros_l = torch.zeros(B, M, dtype=torch.long, device=d)
        marks = MarkInputs(
            valid=torch.ones(B, M, dtype=torch.bool, device=d),
            on_graph=torch.ones(B, M, dtype=torch.bool, device=d),
            gene=g,
            change=torch.full((B, M), self.deletion, dtype=torch.long, device=d),
            parent=zeros_l,
            key_rows=g.unsqueeze(-1).expand(B, M, E).contiguous(),
            key_gap=torch.zeros(B, M, E, dtype=torch.long, device=d),
            replicon=torch.full((B, M), CHROMOSOME_ROW, dtype=torch.long, device=d),
            rel_midpoint=self.rel_mid[g],
            chrom_copy=torch.ones(B, M, device=d),
            gene_copy=torch.zeros(B, M, device=d),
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
        """Head output ``[B, n_targets, param_dim]`` (``param_dim`` axis dropped when 1)."""
        rows = torch.arange(len(idx), device=self.device)
        batch = self.batch(idx)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            if self.n_targets == 1:
                record = self.model(batch, self.no_rows, rows).record
                return record.unsqueeze(1)
            out = self.model(batch, self.no_rows, self.no_rows)
            t = self.model.tokens(batch, rows)
            logits = self.model.multi_record_head(out.h_cls, out.z_s, t)
        shape = (len(idx), self.n_targets, self.param_dim)
        return logits.view(shape) if self.param_dim > 1 else logits.view(shape[:2])

    @torch.no_grad()
    def predict(self, idx: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
        """Point predictions ``[n, n_targets]`` in the labels' own units."""
        self.model.eval()
        outs = [
            self.loss_fn.point(self.forward(idx[i : i + 128]).float()).cpu()
            for i in range(0, len(idx), 128)
        ]
        return torch.cat(outs).numpy() * sd + mu
