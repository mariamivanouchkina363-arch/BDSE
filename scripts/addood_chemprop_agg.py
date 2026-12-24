"""Atom-wise additive aggregation for official Chemprop v2: sum_v ReLU(W h_v + b).

Followed by Chemprop's own predictor with --ffn-num-layers 0 (one linear layer 300->1) this is
sum_v c(h_v) + b with c a one-hidden-layer MLP on the atom embedding (same parameter count as the default FFN).
Importing this module registers the aggregation as `addsum`.

The CLI cannot pass d_h to an aggregation, so a message dimension other than 300 is given by the environment variable
ADDOOD_DH at training time (PREREGISTRATION_gate.md: hidden 200/500 in gate 2, CheMeleon's 2048 in gate 3). The value is
stored in the checkpoint's hyperparameters, so prediction does not need it. Unset, the module behaves as in P3.
"""
import os

import torch
from torch import nn

from chemprop.nn.agg import Aggregation, AggregationRegistry


@AggregationRegistry.register("addsum")
class AtomwiseSumAggregation(Aggregation):
    def __init__(self, dim: int = 0, d_h: int = int(os.environ.get("ADDOOD_DH", 300)), *args, **kwargs):
        super().__init__(dim)
        self.d_h = d_h
        self.g = nn.Sequential(nn.Linear(d_h, d_h), nn.ReLU())
        self.hparams["d_h"] = d_h

    def forward(self, H: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        Hg = self.g(H)
        size = int(batch.max()) + 1
        out = torch.zeros(size, Hg.shape[1], dtype=Hg.dtype, device=Hg.device)
        return out.index_add_(self.dim, batch, Hg)


@AggregationRegistry.register("addsum20")
class ScaledAtomwiseSumAggregation(AtomwiseSumAggregation):
    """Same as addsum but the sum is divided by the constant 20 (about the mean molecule size): a fixed constant
    keeps the readout exactly additive and only changes the initial scale / conditioning."""

    def forward(self, H, batch):
        return super().forward(H, batch) / 20.0
