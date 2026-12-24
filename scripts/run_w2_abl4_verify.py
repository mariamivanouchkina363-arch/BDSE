#!/usr/bin/env python3
"""EXP-V6-W2-ABL4: Controlled Four-Way Static Normalization Ablation vs Mini-Batch BN on Frozen Encoders.

Implements the exact reviewer-recommended control on saved 5-seed frozen `cp_sumlinbn` encoders
for `qm9_alpha@sizeood` and `10k_mr@sizeood`:
  5 arms with IDENTICAL initial physical predictions (w=0, b=0 => f_0(z)===mu_y),
  IDENTICAL per-epoch mini-batch permutations, and IDENTICAL Chemprop Adam+NoamLR schedule (bs=64, 100 ep):
    1. raw          : x = z
    2. center       : x = z - mu_tr
    3. scale        : x = z / sd_tr
    4. center_scale : x = (z - mu_tr) / sd_tr
    5. minibatch_bn : nn.BatchNorm1d(d) (gamma=1, beta=0; train mini-batch stats, eval running stats)

  Negative control: exact unregularized full-data OLS across {raw, center, scale, center_scale}
  verifies training-prediction invariance (max |pred_arm - pred_raw| < 1e-8).

  Recorded per arm (val-best AND final-epoch):
    - b_eff, b_eff / y_tr_mean, |b_eff| / y_tr_mean, |b_eff - b_OLS| / y_tr_mean
    - train_rmse, val_rmse, id_rmse, ood_rmse, ood_slope
    - rms_pred_diff_vs_ols_tr, rms_pred_diff_vs_ols_ood
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def rmse_np(y: np.ndarray, yp: np.ndarray) -> float:
    return float(np.sqrt(np.mean((yp - y) ** 2)))


def ols_slope_np(y: np.ndarray, yp: np.ndarray) -> float:
    yc = y - y.mean()
    d = float(np.dot(yc, yc))
    return float(np.dot(yc, yp - yp.mean()) / d) if d > 0 else float("nan")


def aggregate_seed_dicts_local(dicts: list[dict]) -> dict:
    out = {}
    for k in dicts[0].keys():
        vals = [d[k] for d in dicts]
        if isinstance(vals[0], dict):
            out[k] = aggregate_seed_dicts_local(vals)
        elif isinstance(vals[0], (int, float, np.floating, np.integer)):
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "values": [float(x) for x in arr],
            }
        else:
            out[k] = vals[0]
    return out


def ols_fit_on_x(x_tr: np.ndarray, y_tr: np.ndarray, rcond: float = 1e-10) -> tuple[np.ndarray, float]:
    """Exact unregularized full-data affine OLS via centered float64 SVD."""
    x64 = x_tr.astype(np.float64)
    y64 = y_tr.astype(np.float64)
    x_bar = x64.mean(axis=0)
    y_bar = float(y64.mean())
    w, _, _, _ = np.linalg.lstsq(x64 - x_bar[None, :], y64 - y_bar, rcond=rcond)
    b0 = float(y_bar - np.dot(w, x_bar))
    return w, b0


def check_ols_invariance(z_tr: np.ndarray, y_tr: np.ndarray) -> dict:
    """Negative control: verify exact unregularized OLS training predictions are invariant to invertible affine transforms."""
    z64 = z_tr.astype(np.float64)
    y64 = y_tr.astype(np.float64)
    mu = z64.mean(axis=0)
    sd = z64.std(axis=0)
    sd_safe = np.where(sd > 1e-8, sd, 1.0)

    transforms = {
        "raw": z64,
        "center": z64 - mu[None, :],
        "scale": z64 / sd_safe[None, :],
        "center_scale": (z64 - mu[None, :]) / sd_safe[None, :],
    }
    w_raw, b_raw = ols_fit_on_x(transforms["raw"], y64)
    pred_raw = transforms["raw"] @ w_raw + b_raw
    diffs = {}
    for name, X in transforms.items():
        w, b0 = ols_fit_on_x(X, y64)
        pred = X @ w + b0
        diffs[f"max_tr_pred_diff_{name}_vs_raw"] = float(np.max(np.abs(pred - pred_raw)))
        diffs[f"rms_tr_pred_diff_{name}_vs_raw"] = float(np.sqrt(np.mean((pred - pred_raw) ** 2)))
    return {
        "beta_raw": w_raw,
        "b_eff_raw": b_raw,
        "pred_tr_raw": pred_raw,
        "invariance_diag": diffs,
    }


def run_five_arms_single_seed(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    z_val: np.ndarray,
    y_val: np.ndarray,
    z_id: np.ndarray,
    y_id: np.ndarray,
    z_ood: np.ndarray,
    y_ood: np.ndarray,
    device,
    epochs: int = 100,
    bs: int = 64,
    init_lr: float = 1e-4,
    max_lr: float = 1e-3,
    final_lr: float = 1e-4,
    seed: int = 0,
) -> dict:
    import torch
    import torch.nn as nn

    # 1. Exact OLS baseline + invariance negative control
    ols_info = check_ols_invariance(z_tr, y_tr)
    beta_ols = ols_info["beta_raw"]
    b_ols = ols_info["b_eff_raw"]
    yp_tr_ols = z_tr @ beta_ols + b_ols
    yp_id_ols = z_id @ beta_ols + b_ols
    yp_ood_ols = z_ood @ beta_ols + b_ols

    mu_y = float(np.mean(y_tr))
    sd_y = float(np.std(y_tr))
    sd_y = sd_y if sd_y > 1e-12 else 1.0

    # Full-train static statistics computed strictly on train
    mu_z = z_tr.mean(axis=0).astype(np.float64)
    sd_z = z_tr.std(axis=0).astype(np.float64)
    sd_z_safe = np.where(sd_z > 1e-8, sd_z, 1.0)

    # Pre-generate IDENTICAL mini-batch permutations across all 5 arms
    gen = torch.Generator(device=device)
    gen.manual_seed(1000 + seed)
    n = len(z_tr)
    perms = [torch.randperm(n, generator=gen, device=device) for _ in range(epochs)]

    yt_tr = torch.tensor((y_tr - mu_y) / sd_y, dtype=torch.float32, device=device)
    d = z_tr.shape[1]

    arms = ["raw", "center", "scale", "center_scale", "minibatch_bn"]
    out = {
        "ols_raw": {
            "b_eff": float(b_ols),
            "b_eff_over_ytr": float(b_ols / abs(mu_y)),
            "abs_b_eff_over_ytr": float(abs(b_ols) / abs(mu_y)),
            "train_rmse": rmse_np(y_tr, yp_tr_ols),
            "id_rmse": rmse_np(y_id, yp_id_ols),
            "ood_rmse": rmse_np(y_ood, yp_ood_ols),
            "ood_slope": ols_slope_np(y_ood, yp_ood_ols),
        },
        "ols_invariance_neg_control": ols_info["invariance_diag"],
    }

    def transform_np(Z: np.ndarray, arm: str) -> np.ndarray:
        if arm in ("raw", "minibatch_bn"):
            return Z.astype(np.float32)
        if arm == "center":
            return (Z - mu_z[None, :]).astype(np.float32)
        if arm == "scale":
            return (Z / sd_z_safe[None, :]).astype(np.float32)
        if arm == "center_scale":
            return ((Z - mu_z[None, :]) / sd_z_safe[None, :]).astype(np.float32)
        raise ValueError(arm)

    for arm in arms:
        Xtr = torch.tensor(transform_np(z_tr, arm), dtype=torch.float32, device=device)
        Xval = torch.tensor(transform_np(z_val, arm), dtype=torch.float32, device=device)
        Xid = torch.tensor(transform_np(z_id, arm), dtype=torch.float32, device=device)
        Xood = torch.tensor(transform_np(z_ood, arm), dtype=torch.float32, device=device)
        Xzero = torch.tensor(transform_np(np.zeros((1, d), dtype=np.float64), arm), dtype=torch.float32, device=device)

        bn = nn.BatchNorm1d(d).to(device) if arm == "minibatch_bn" else nn.Identity().to(device)
        lin = nn.Linear(d, 1, bias=True).to(device)
        # STRICT INITIAL PHYSICAL PREDICTION MATCH: w=0, b=0 => f_0(z) === mu_y for every z across ALL 5 arms!
        with torch.no_grad():
            lin.weight.zero_()
            lin.bias.zero_()
            if arm == "minibatch_bn":
                bn.weight.fill_(1.0)
                bn.bias.zero_()

        params = list(bn.parameters()) + list(lin.parameters())
        opt = torch.optim.Adam(params, lr=init_lr)

        # Drop trailing batch of size 1 identically across all 5 arms so update step count matches EXACTLY
        n_full_batches = n // bs
        rem = n % bs
        n_batches_ep = n_full_batches + (1 if rem >= 2 else 0)
        warmup_steps = 2 * n_batches_ep
        total_steps = epochs * n_batches_ep
        step = 0

        best_val = float("inf")
        best_epoch = -1
        best_state = None

        for ep in range(epochs):
            bn.train()
            lin.train()
            X_shuf = Xtr[perms[ep]]
            y_shuf = yt_tr[perms[ep]]
            for b_idx in range(n_batches_ep):
                i = b_idx * bs
                xb = X_shuf[i : i + bs]
                yb = y_shuf[i : i + bs]
                step += 1
                if step <= warmup_steps:
                    lr = init_lr + (max_lr - init_lr) * (step / warmup_steps)
                else:
                    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                    lr = max_lr * ((final_lr / max_lr) ** prog)
                opt.param_groups[0]["lr"] = lr
                pred = lin(bn(xb)).squeeze(-1)
                loss = torch.mean((pred - yb) ** 2)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

            bn.eval()
            lin.eval()
            with torch.no_grad():
                vp = lin(bn(Xval)).squeeze(-1).cpu().numpy().astype(np.float64) * sd_y + mu_y
                vr = rmse_np(y_val, vp)
                if np.isfinite(vr) and vr < best_val:
                    best_val = vr
                    best_epoch = ep
                    best_state = {
                        "bn": {k: v.detach().clone() for k, v in bn.state_dict().items()},
                        "lin": {k: v.detach().clone() for k, v in lin.state_dict().items()},
                    }

        def eval_current() -> dict:
            bn.eval()
            lin.eval()
            with torch.no_grad():
                b_eff = float(lin(bn(Xzero)).item() * sd_y + mu_y)
                yp_tr = lin(bn(Xtr)).squeeze(-1).cpu().numpy().astype(np.float64) * sd_y + mu_y
                yp_val = lin(bn(Xval)).squeeze(-1).cpu().numpy().astype(np.float64) * sd_y + mu_y
                yp_id = lin(bn(Xid)).squeeze(-1).cpu().numpy().astype(np.float64) * sd_y + mu_y
                yp_ood = lin(bn(Xood)).squeeze(-1).cpu().numpy().astype(np.float64) * sd_y + mu_y
            return {
                "b_eff": b_eff,
                "b_eff_over_ytr": float(b_eff / abs(mu_y)),
                "abs_b_eff_over_ytr": float(abs(b_eff) / abs(mu_y)),
                "abs_b_minus_ols_over_ytr": float(abs(b_eff - b_ols) / abs(mu_y)),
                "train_rmse": rmse_np(y_tr, yp_tr),
                "val_rmse": rmse_np(y_val, yp_val),
                "id_rmse": rmse_np(y_id, yp_id),
                "ood_rmse": rmse_np(y_ood, yp_ood),
                "ood_slope": ols_slope_np(y_ood, yp_ood),
                "rms_pred_diff_vs_ols_tr": rmse_np(yp_tr_ols, yp_tr),
                "rms_pred_diff_vs_ols_ood": rmse_np(yp_ood_ols, yp_ood),
            }

        final_metrics = eval_current()
        assert best_state is not None, f"NaN divergence in arm={arm} seed={seed}"
        bn.load_state_dict(best_state["bn"])
        lin.load_state_dict(best_state["lin"])
        best_metrics = eval_current()
        best_metrics["best_epoch"] = float(best_epoch)
        best_metrics["total_steps"] = float(step)
        out[arm] = {"val_best": best_metrics, "final_epoch": final_metrics}

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=100)
    args = ap.parse_args()

    ROOT = args.root
    sys.path.insert(0, str(ROOT / "scripts"))
    import pandas as pd
    import torch
    import chemprop_plug  # noqa: F401
    import expc2_plug  # noqa: F401
    from expc2_plug import SumLayerNormAggregation  # noqa: F401

    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([SumLayerNormAggregation])

    from chemprop.models import MPNN
    from run_icml_v6_diagnostics import extract_features_general
    from run_theory_bridge_exp3 import DEVICE, build_dataloaders_for_split

    t0 = time.time()
    target_tasks = [
        ("X4-a", "qm9_alpha", "sizeood"),
        ("X4-b", "10k_mr", "sizeood"),
    ]
    out = {
        "schema": "icml2027-v6-w2-abl4-verify",
        "contract_id": "EXP-V6-W2-ABL4",
        "generated_utc": utc(),
        "device": str(DEVICE),
        "bs": args.bs,
        "epochs": args.epochs,
        "tasks": {},
    }

    for block, task, split in target_tasks:
        tk = f"{task}@{split}"
        split_csv = ROOT / "data" / "splits" / f"{tk}.csv"
        df = pd.read_csv(split_csv, low_memory=False)
        loaders, _ = build_dataloaders_for_split(split_csv, batch_size=1024)
        y_tr = df[df["split"] == "train"]["y"].to_numpy(dtype=np.float64)
        y_val = df[df["split"] == "val"]["y"].to_numpy(dtype=np.float64)
        y_id = df[df["split"] == "id"]["y"].to_numpy(dtype=np.float64)
        y_ood = df[df["split"] == "ood"]["y"].to_numpy(dtype=np.float64)

        print(f"\n=== EXP-V6-W2-ABL4: {tk} (5 seeds, matched init/order/steps, bs={args.bs}) ===", flush=True)
        seed_rows = []
        for s in range(5):
            ckpt = ROOT / "runs_icml" / block / tk / "cp_sumlinbn" / f"seed{s}" / "chemprop" / "model_0" / "best.pt"
            model = MPNN.load_from_file(ckpt)
            feats = extract_features_general(model, loaders)
            row = run_five_arms_single_seed(
                feats["train"]["z_raw"].astype(np.float64), y_tr,
                feats["val"]["z_raw"].astype(np.float64), y_val,
                feats["id"]["z_raw"].astype(np.float64), y_id,
                feats["ood"]["z_raw"].astype(np.float64), y_ood,
                device=DEVICE, epochs=args.epochs, bs=args.bs, seed=s,
            )
            seed_rows.append(row)

        agg = aggregate_seed_dicts_local(seed_rows)
        out["tasks"][tk] = agg
        inv = agg["ols_invariance_neg_control"]
        print(
            f"  OLS neg-control max pred diff vs raw: center={inv['max_tr_pred_diff_center_vs_raw']['max']:.2e}, "
            f"scale={inv['max_tr_pred_diff_scale_vs_raw']['max']:.2e}, "
            f"c+s={inv['max_tr_pred_diff_center_scale_vs_raw']['max']:.2e}",
            flush=True,
        )
        ols = agg["ols_raw"]
        print(
            f"  {'ols_raw':13s}: b/y={ols['b_eff_over_ytr']['mean']*100:+6.2f}% | "
            f"tr={ols['train_rmse']['mean']:.4g} | OOD={ols['ood_rmse']['mean']:.4g}",
            flush=True,
        )
        for arm in ["raw", "center", "scale", "center_scale", "minibatch_bn"]:
            m = agg[arm]["val_best"]
            print(
                f"  {arm:13s}: b/y={m['b_eff_over_ytr']['mean']*100:+6.2f}% (|b-OLS|={m['abs_b_minus_ols_over_ytr']['mean']*100:.2f}%) | "
                f"tr={m['train_rmse']['mean']:.4g} | dOLS_tr={m['rms_pred_diff_vs_ols_tr']['mean']:.4g} | "
                f"dOLS_ood={m['rms_pred_diff_vs_ols_ood']['mean']:.4g} | OOD={m['ood_rmse']['mean']:.4g}",
                flush=True,
            )

    out_p = ROOT / "results_table_inputs" / "w2_abl4_verify_v6.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s. Wrote {out_p} ({out_p.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
