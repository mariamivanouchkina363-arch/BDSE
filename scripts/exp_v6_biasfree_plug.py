"""Chemprop v2.2.4 CLI wrapper for ICML 2027 v6 (EXP-V6-T1 & EXP-V6-T3).

Supports:
  - `EXPV6_BIAS_FREE_MLP=1`:
      Enforces a strictly 1-positively-homogeneous post-aggregation ReLU MLP:
        f(0) == 0  and  f(c * z) == c * f(z)  for all c >= 0.
      Implementation:
        * Requires model.bn to be nn.Identity (no BatchNorm mean shift).
        * Zeroes and freezes biases of every hidden nn.Linear inside model.predictor.ffn.
        * Sets and freezes the final output nn.Linear bias to -mu_y / sigma_y so that
          UnscaleTransform(w_out^T h - mu_y / sigma_y) == (sigma_y * w_out)^T h.
  - `EXPC2_ZERO_INTERCEPT=1`:
      Same exact zero-intercept constraint for 0-hidden-layer linear heads (sum_linear_nobias).
  - Keeps `addsum` and `sum_ln` registrations available.
"""
import os
import os.path as osp
import sys

import torch
from torch import nn

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import addood_chemprop_agg  # noqa: E402,F401  (registers addsum)
import expc2_plug  # noqa: E402,F401           (registers sum_ln)
import chemprop.cli.train as cli_train  # noqa: E402
from chemprop.cli.main import main  # noqa: E402

_prev_build_model = cli_train.build_model


def _collect_ffn_linears(ffn: nn.Module) -> list[nn.Linear]:
    return [m for m in ffn.modules() if isinstance(m, nn.Linear)]


def _v6_build_model(args, *a, **kw):
    model = _prev_build_model(args, *a, **kw)
    if os.environ.get("EXPV6_BIAS_FREE_MLP") == "1":
        assert isinstance(model.bn, nn.Identity), "EXPV6_BIAS_FREE_MLP requires no BatchNorm (--batch-norm must be off)"
        linears = _collect_ffn_linears(model.predictor.ffn)
        assert len(linears) >= 2, f"Expected >=2 Linear layers in MLP FFN, got {len(linears)}"
        ot = model.predictor.output_transform
        mu = ot.mean.detach().reshape(-1)
        sd = ot.scale.detach().reshape(-1)
        with torch.no_grad():
            for hid_lin in linears[:-1]:
                assert hid_lin.bias is not None
                hid_lin.bias.zero_()
                hid_lin.bias.requires_grad_(False)
            out_lin = linears[-1]
            assert out_lin.bias is not None
            out_lin.bias.copy_(-mu / sd)
            out_lin.bias.requires_grad_(False)
    return model


cli_train.build_model = _v6_build_model


def verify_homogeneity(model, d_h: int = 300) -> dict:
    """Strictly check f(0) == 0 and f(2z) == 2*f(z) in eval mode."""
    model = model.eval().cpu()
    with torch.no_grad():
        f0 = float(model.predictor(torch.zeros(1, d_h)).item())
        g = torch.Generator().manual_seed(2027)
        z = torch.randn(32, d_h, generator=g)
        f1 = model.predictor(z).squeeze(-1)
        f2 = model.predictor(2.0 * z).squeeze(-1)
        rel_err = float(torch.max(torch.abs(f2 - 2.0 * f1) / torch.clamp(torch.abs(f1), min=1.0)).item())
    return {"f_zero": f0, "homogeneity_rel_err_2x": rel_err}


if __name__ == "__main__":
    main()
