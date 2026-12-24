"""Chemprop CLI wrapper for Exp C2 (BN/LN/zero-intercept ablation).

Registers `sum_ln` (sum pooling followed by LayerNorm, which is non-affine / scale-invariant)
without touching archived chemprop_plug.py or addood_chemprop_agg.py.
Also supports EXPC2_ZERO_INTERCEPT=1 to freeze the linear head bias to -mu_y / sigma_y so
that UnscaleTransform(w^T z - mu_y/sigma_y) == (sigma_y w)^T z (exact f(0) == 0, b == 0).
"""
import os
import os.path as osp
import sys

import torch
from torch import nn

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import addood_chemprop_agg  # noqa: E402,F401  (keep addsum available)
import chemprop.cli.train as cli_train  # noqa: E402
from chemprop.cli.main import main  # noqa: E402
from chemprop.nn.agg import Aggregation, AggregationRegistry  # noqa: E402


@AggregationRegistry.register("sum_ln")
class SumLayerNormAggregation(Aggregation):
    """Sum pooling followed by LayerNorm(d_h): non-affine per-molecule normalization."""

    def __init__(self, dim: int = 0, d_h: int = int(os.environ.get("ADDOOD_DH", 300)), *args, **kwargs):
        super().__init__(dim)
        self.d_h = int(d_h)
        self.ln = nn.LayerNorm(self.d_h)
        self.hparams["d_h"] = self.d_h

    def forward(self, H: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        size = int(batch.max()) + 1
        out = torch.zeros(size, H.shape[1], dtype=H.dtype, device=H.device)
        z = out.index_add_(self.dim, batch, H)
        return self.ln(z)


_orig_build_model = cli_train.build_model


def _expc2_build_model(args, *a, **kw):
    model = _orig_build_model(args, *a, **kw)
    if os.environ.get("EXPC2_ZERO_INTERCEPT") == "1":
        lin = model.predictor.ffn[0][0]
        ot = model.predictor.output_transform
        assert isinstance(lin, nn.Linear) and lin.bias is not None, "Expected single linear head with bias"
        assert isinstance(model.bn, nn.Identity), "Zero-intercept homogeneous variant requires no BN"
        mu = ot.mean.detach().reshape(-1)
        sd = ot.scale.detach().reshape(-1)
        with torch.no_grad():
            lin.bias.copy_(-mu / sd)
        lin.bias.requires_grad_(False)
    return model


cli_train.build_model = _expc2_build_model

if __name__ == "__main__":
    main()
