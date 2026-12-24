#!/usr/bin/env python3
"""EXP-V6-W2-FIXED: Fixed-Encoder Head Optimization (Adam free vs BN vs zero) & 4-Encoder Co-Adaptation Audit.

Runs across 4 GPUs in parallel via --tasks / --out + --merge.
Contract: EXP-V6-W2-FIXED (Claim C1, reviewer_requested / claim_critical, inScope=true) — ZERO encoder retraining!

Part A (Fixed-encoder Adam control on frozen cp_sumlinbn encoders, 7 tasks x 5 seeds):
  Directly tests Proposition 3.3(ii)-(iii) with ZERO encoder movement using Chemprop's exact default
  optimizer/schedule/batch size (Adam, 2-epoch linear warmup 1e-4->1e-3 + exponential decay 1e-3->1e-4,
  100 epochs, bs=64, val-best checkpoint):
    - fixed_adam_free : free bias linear head (b initialized ~ U(-1/sqrt(d), 1/sqrt(d)) in standardized units)
    - fixed_adam_bn   : BatchNorm1d(d) before linear layer (same affine class)
    - fixed_adam_zero : b_out = -mu_y / sigma_y frozen (exact b_eff === 0)
  Compared directly against exact closed-form SVD OLS(free b) on the SAME frozen features.

Part B (Complete 4-encoder frozen-feature OLS & geometry audit, 7 tasks x 5 seeds):
  Evaluates exact closed-form OLS(free b), Ridge(b=0), corr(||z||, n), and per-size mean(beta_OLS^T z / n)
  on frozen encoders of all four saved 5-seed head families:
    - cp_sum            (sum-MLP)
    - sum_linear        (sum-Lin)
    - cp_sumlinbn       (sum-BN-Lin)
    - sum_linear_nobias (sum-Lin-0)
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


def train_fixed_head_chemprop_adam(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    z_val: np.ndarray,
    y_val: np.ndarray,
    z_id: np.ndarray,
    y_id: np.ndarray,
    z_ood: np.ndarray,
    y_ood: np.ndarray,
    n_tr: np.ndarray,
    n_ood: np.ndarray,
    mode: str,
    device,
    epochs: int = 100,
    bs: int = 64,
    init_lr: float = 1e-4,
    max_lr: float = 1e-3,
    final_lr: float = 1e-4,
    seed: int = 0,
) -> dict:
    """Train ONLY the post-aggregation linear head on fixed frozen features with Chemprop's exact Adam+NoamLR."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    mu_y = float(np.mean(y_tr))
    sd_y = float(np.std(y_tr))
    sd_y = sd_y if sd_y > 1e-12 else 1.0

    Ztr = torch.tensor(z_tr, dtype=torch.float32, device=device)
    yt_tr = torch.tensor((y_tr - mu_y) / sd_y, dtype=torch.float32, device=device)
    Zval = torch.tensor(z_val, dtype=torch.float32, device=device)
    Zid = torch.tensor(z_id, dtype=torch.float32, device=device)
    Zood = torch.tensor(z_ood, dtype=torch.float32, device=device)
    d = z_tr.shape[1]

    bn = nn.BatchNorm1d(d).to(device) if mode == "bn" else nn.Identity().to(device)
    lin = nn.Linear(d, 1, bias=True).to(device)
    if mode == "zero":
        with torch.no_grad():
            lin.bias.fill_(-mu_y / sd_y)
        lin.bias.requires_grad_(False)

    params = list(bn.parameters()) + [p for p in lin.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=init_lr)

    n = len(Ztr)
    steps_per_ep = max(1, (n + bs - 1) // bs)
    warmup_steps = 2 * steps_per_ep
    total_steps = epochs * steps_per_ep
    step = 0
    best_val = float("inf")
    best_state = None
    best_epoch = -1

    for ep in range(epochs):
        bn.train()
        lin.train()
        perm = torch.randperm(n, device=device)
        # Pre-gather shuffled tensors once per epoch for fast inner loop
        Z_shuf = Ztr[perm]
        y_shuf = yt_tr[perm]
        for i in range(0, n, bs):
            zb = Z_shuf[i : i + bs]
            yb = y_shuf[i : i + bs]
            if len(zb) < 2 and mode == "bn":
                continue
            step += 1
            if step <= warmup_steps:
                lr = init_lr + (max_lr - init_lr) * (step / warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr = max_lr * ((final_lr / max_lr) ** prog)
            opt.param_groups[0]["lr"] = lr
            pred = lin(bn(zb)).squeeze(-1)
            loss = torch.mean((pred - yb) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        bn.eval()
        lin.eval()
        with torch.no_grad():
            vp = lin(bn(Zval)).squeeze(-1).cpu().numpy().astype(np.float64) * sd_y + mu_y
            vr = rmse_np(y_val, vp)
            if np.isfinite(vr) and vr < best_val:
                best_val = vr
                best_epoch = ep
                best_state = {
                    "bn": {k: v.detach().clone() for k, v in bn.state_dict().items()},
                    "lin": {k: v.detach().clone() for k, v in lin.state_dict().items()},
                }

    assert best_state is not None, f"Diverged to NaN in mode={mode} seed={seed}"
    bn.load_state_dict(best_state["bn"])
    lin.load_state_dict(best_state["lin"])
    bn.eval()
    lin.eval()
    with torch.no_grad():
        zero_in = torch.zeros((1, d), dtype=torch.float32, device=device)
        b_eff = float(lin(bn(zero_in)).item() * sd_y + mu_y)
        yp_tr = lin(bn(Ztr)).squeeze(-1).cpu().numpy().astype(np.float64) * sd_y + mu_y
        yp_id = lin(bn(Zid)).squeeze(-1).cpu().numpy().astype(np.float64) * sd_y + mu_y
        yp_ood = lin(bn(Zood)).squeeze(-1).cpu().numpy().astype(np.float64) * sd_y + mu_y

    lin_tr = yp_tr - b_eff
    n_tr64 = np.maximum(n_tr.astype(np.float64), 1.0)
    return {
        "b_eff": float(b_eff),
        "b_eff_over_ytr_mean": float(b_eff / max(abs(mu_y), 1e-12)),
        "abs_b_eff_over_ytr_mean": float(abs(b_eff) / max(abs(mu_y), 1e-12)),
        "slope_ratio_tr": float(np.mean(lin_tr / n_tr64) / max(abs(float(np.mean(y_tr / n_tr64))), 1e-12)),
        "train_rmse": rmse_np(y_tr, yp_tr),
        "val_rmse": float(best_val),
        "id_rmse": rmse_np(y_id, yp_id),
        "ood_rmse": rmse_np(y_ood, yp_ood),
        "ood_slope": ols_slope_np(y_ood, yp_ood),
        "best_epoch": float(best_epoch),
    }


def run_self_test() -> None:
    import torch

    rng = np.random.default_rng(2027)
    d = 32
    n_tr = rng.choice([7, 8], size=600, p=[0.18, 0.82]).astype(np.float64)
    n_val = rng.choice([7, 8], size=150, p=[0.18, 0.82]).astype(np.float64)
    n_ood = rng.integers(12, 30, size=200).astype(np.float64)
    base_h = np.abs(rng.normal(2.5, 0.25, size=(1, d)))
    z_tr = n_tr[:, None] * (base_h + rng.normal(0.0, 0.10, size=(len(n_tr), d)))
    z_val = n_val[:, None] * (base_h + rng.normal(0.0, 0.10, size=(len(n_val), d)))
    z_ood = n_ood[:, None] * (base_h + rng.normal(0.0, 0.10, size=(len(n_ood), d)))
    w_true = rng.uniform(0.1, 0.5, size=d)
    y_tr = z_tr @ w_true + rng.normal(0.0, 0.05, size=len(n_tr))
    y_val = z_val @ w_true + rng.normal(0.0, 0.05, size=len(n_val))
    y_ood = z_ood @ w_true + rng.normal(0.0, 0.05, size=len(n_ood))

    dev = torch.device("cpu")
    r_free = train_fixed_head_chemprop_adam(z_tr, y_tr, z_val, y_val, z_val, y_val, z_ood, y_ood, n_tr, n_ood, "free", dev, epochs=40, bs=64)
    r_bn = train_fixed_head_chemprop_adam(z_tr, y_tr, z_val, y_val, z_val, y_val, z_ood, y_ood, n_tr, n_ood, "bn", dev, epochs=40, bs=64)
    r_zero = train_fixed_head_chemprop_adam(z_tr, y_tr, z_val, y_val, z_val, y_val, z_ood, y_ood, n_tr, n_ood, "zero", dev, epochs=40, bs=64)
    assert r_bn["ood_rmse"] < r_free["ood_rmse"]
    assert abs(r_zero["b_eff"]) < 1e-4
    print(
        f"SELF-TEST PASS: free(|b|/y={r_free['abs_b_eff_over_ytr_mean']*100:.1f}%, OOD={r_free['ood_rmse']:.2f}) vs "
        f"bn(|b|/y={r_bn['abs_b_eff_over_ytr_mean']*100:.1f}%, OOD={r_bn['ood_rmse']:.2f}) vs "
        f"zero(OOD={r_zero['ood_rmse']:.2f})"
    )


def merge_shards(shard_paths: list[Path], out_path: Path) -> None:
    merged = None
    for sp in shard_paths:
        d = json.loads(sp.read_text(encoding="utf-8"))
        if merged is None:
            merged = d
            merged["merged_from"] = [sp.name]
        else:
            merged["tasks"].update(d["tasks"])
            merged["merged_from"].append(sp.name)
    assert merged is not None
    merged["generated_utc"] = utc()
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"Merged {len(shard_paths)} shards ({len(merged['tasks'])} tasks) -> {out_path} ({out_path.stat().st_size} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tasks", type=str, default="", help="Comma-separated task@split filter (empty = all 7)")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", type=str, default="w2_fixed_verify_v6.json")
    ap.add_argument("--merge", nargs="*", default=None, help="Merge shard JSON paths into --out")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    ROOT = args.root
    if args.merge:
        merge_shards([Path(p) for p in args.merge], ROOT / "results_table_inputs" / args.out)
        return

    sys.path.insert(0, str(ROOT / "scripts"))
    import pandas as pd
    import torch
    import chemprop_plug  # noqa: F401
    import expc2_plug  # noqa: F401
    from expc2_plug import SumLayerNormAggregation  # noqa: F401

    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([SumLayerNormAggregation])

    from chemprop.models import MPNN
    from run_icml_v6_diagnostics import CORE_TASKS, extract_features_general
    from run_theory_bridge_exp3 import DEVICE, build_dataloaders_for_split, fill_x5_truth, load_raw_truth_maps
    from run_w2_ols_verify import eval_linear_head, fit_affine_ols_exact, fit_zero_intercept_ridge_physical

    t0 = time.time()
    wanted = set(x.strip() for x in args.tasks.split(",") if x.strip())
    tasks = [t for t in CORE_TASKS if (not wanted or f"{t[1]}@{t[2]}" in wanted)]
    print(f"EXP-V6-W2-FIXED starting on {DEVICE} tasks={[f'{t[1]}@{t[2]}' for t in tasks]} bs={args.bs} ep={args.epochs}", flush=True)

    qm9_truth, qm40_truth = load_raw_truth_maps()
    loader_cache: dict[str, tuple[dict, dict]] = {}

    out = {
        "schema": "icml2027-v6-w2-fixed-verify",
        "contract_id": "EXP-V6-W2-FIXED",
        "generated_utc": utc(),
        "device": str(DEVICE),
        "bs": args.bs,
        "epochs": args.epochs,
        "tasks": {},
    }

    for block, task, split in tasks:
        tk = f"{task}@{split}"
        is_qm40 = split == "qm40qp"
        split_csv = ROOT / "data" / "splits" / f"{tk}.csv"
        df = pd.read_csv(split_csv, low_memory=False)
        if is_qm40:
            df = fill_x5_truth(df, task.removeprefix("qm9_"), qm9_truth, qm40_truth)

        fam = f"{'qm9' if task.startswith('qm9_') else task}@{split}"
        if fam not in loader_cache:
            loader_cache[fam] = build_dataloaders_for_split(split_csv, batch_size=1024)
        loaders, meta = loader_cache[fam]

        y_tr = df[df["split"] == "train"]["y"].to_numpy(dtype=np.float64)
        y_val = df[df["split"] == "val"]["y"].to_numpy(dtype=np.float64)
        y_id = df[df["split"] == "id"]["y"].to_numpy(dtype=np.float64)
        y_ood = df[df["split"] == "ood"]["y"].to_numpy(dtype=np.float64)
        n_tr = meta["train"]["n_heavy"]
        n_ood = meta["ood"]["n_heavy"]

        print(f"\n=== Task {tk} (block={block}) ===", flush=True)
        out["tasks"][tk] = {"part_a_fixed_cp_sumlinbn": {}, "part_b_four_encoders": {}}

        # Part B + Part A together so cp_sumlinbn features are extracted only once per seed!
        encoders = [
            ("sum_mlp", lambda s: ROOT / "runs_icml" / block / tk / "cp_sum" / f"seed{s}" / "chemprop" / "model_0" / "best.pt"),
            ("sum_linear", lambda s: ROOT / "runs_icml" / "ExpC2_norm" / tk / "sum_linear" / f"seed{s}" / "chemprop" / "model_0" / "best.pt"),
            ("cp_sumlinbn", lambda s: ROOT / "runs_icml" / block / tk / "cp_sumlinbn" / f"seed{s}" / "chemprop" / "model_0" / "best.pt"),
            ("sum_lin_nobias", lambda s: ROOT / "runs_icml" / "ExpC2_norm" / tk / "sum_linear_nobias" / f"seed{s}" / "chemprop" / "model_0" / "best.pt"),
        ]

        part_a_rows = []
        for ename, ckpt_fn in encoders:
            enc_rows = []
            for s in range(5):
                ckpt = ckpt_fn(s)
                if not ckpt.is_file():
                    raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
                model = MPNN.load_from_file(ckpt)
                feats = extract_features_general(model, loaders)

                z_tr = feats["train"]["z_raw"].astype(np.float64)
                z_val = feats["val"]["z_raw"].astype(np.float64)
                z_id = feats["id"]["z_raw"].astype(np.float64)
                z_ood = feats["ood"]["z_raw"].astype(np.float64)
                orig_ood = rmse_np(y_ood, feats["ood"]["y_pred"])
                orig_id = rmse_np(y_id, feats["id"]["y_pred"])

                zn_tr = np.linalg.norm(z_tr, axis=1)
                corr_zn = float(np.corrcoef(n_tr, zn_tr)[0, 1]) if np.std(n_tr) > 0 and np.std(zn_tr) > 0 else float("nan")

                beta_ols, b_ols, diag_ols = fit_affine_ols_exact(z_tr, y_tr, rcond=1e-10)
                m_ols = eval_linear_head(beta_ols, b_ols, z_tr, y_tr, n_tr, z_id, y_id, z_ood, y_ood, n_ood, orig_ood)
                m_ols.update(diag_ols)

                beta_z0, b_z0, diag_z0 = fit_zero_intercept_ridge_physical(z_tr, y_tr, z_val, y_val)
                m_z0 = eval_linear_head(beta_z0, b_z0, z_tr, y_tr, n_tr, z_id, y_id, z_ood, y_ood, n_ood, orig_ood)
                m_z0.update(diag_z0)

                # Per-size linear slope check on train (smallest vs largest populated n bin)
                lin_per_n = (z_tr @ beta_ols) / np.maximum(n_tr.astype(np.float64), 1.0)
                y_per_n = y_tr / np.maximum(n_tr.astype(np.float64), 1.0)
                n_vals, counts = np.unique(n_tr, return_counts=True)
                pop = n_vals[counts >= 20]
                lo_n, hi_n = int(pop[0]), int(pop[-1])
                lo_ratio = float(np.mean(lin_per_n[n_tr == lo_n]) / max(abs(float(np.mean(y_per_n[n_tr == lo_n]))), 1e-12))
                hi_ratio = float(np.mean(lin_per_n[n_tr == hi_n]) / max(abs(float(np.mean(y_per_n[n_tr == hi_n]))), 1e-12))

                enc_rows.append({
                    "orig_id_rmse": float(orig_id),
                    "orig_ood_rmse": float(orig_ood),
                    "corr_norm_n": corr_zn,
                    "mean_norm_tr": float(np.mean(zn_tr)),
                    "lo_n_slope_ratio": lo_ratio,
                    "hi_n_slope_ratio": hi_ratio,
                    "ols_free_int": m_ols,
                    "ridge_zero_int": m_z0,
                })

                if ename == "cp_sumlinbn":
                    r_free = train_fixed_head_chemprop_adam(
                        z_tr, y_tr, z_val, y_val, z_id, y_id, z_ood, y_ood, n_tr, n_ood,
                        mode="free", device=DEVICE, epochs=args.epochs, bs=args.bs, seed=s,
                    )
                    r_bn = train_fixed_head_chemprop_adam(
                        z_tr, y_tr, z_val, y_val, z_id, y_id, z_ood, y_ood, n_tr, n_ood,
                        mode="bn", device=DEVICE, epochs=args.epochs, bs=args.bs, seed=s,
                    )
                    r_zero = train_fixed_head_chemprop_adam(
                        z_tr, y_tr, z_val, y_val, z_id, y_id, z_ood, y_ood, n_tr, n_ood,
                        mode="zero", device=DEVICE, epochs=args.epochs, bs=args.bs, seed=s,
                    )
                    part_a_rows.append({
                        "ols_free_int": m_ols,
                        "fixed_adam_free": r_free,
                        "fixed_adam_bn": r_bn,
                        "fixed_adam_zero": r_zero,
                        "bn_minus_ols_beff_pct": float(
                            abs(r_bn["b_eff"] - m_ols["b_eff"]) / max(abs(float(np.mean(y_tr))), 1e-12)
                        ),
                    })

            agg_e = aggregate_seed_dicts_local(enc_rows)
            out["tasks"][tk]["part_b_four_encoders"][ename] = agg_e
            print(
                f"  [Part B {ename:14s}] orig_OOD={agg_e['orig_ood_rmse']['mean']:.4g} | "
                f"OLS: |b|/y={agg_e['ols_free_int']['abs_b_eff_over_ytr_mean']['mean']*100:5.2f}% OOD={agg_e['ols_free_int']['ood_rmse']['mean']:.4g} | "
                f"Rdg0: tr={agg_e['ridge_zero_int']['train_rmse']['mean']:.4g} OOD={agg_e['ridge_zero_int']['ood_rmse']['mean']:.4g} | "
                f"corr(||z||,n)={agg_e['corr_norm_n']['mean']:.3f} lo/hi={agg_e['lo_n_slope_ratio']['mean']:.2f}/{agg_e['hi_n_slope_ratio']['mean']:.2f}",
                flush=True,
            )

        agg_a = aggregate_seed_dicts_local(part_a_rows)
        out["tasks"][tk]["part_a_fixed_cp_sumlinbn"] = agg_a
        print(
            f"  [Part A FIXED cp_sumlinbn bs={args.bs}] "
            f"OLS(|b|/y={agg_a['ols_free_int']['abs_b_eff_over_ytr_mean']['mean']*100:5.2f}%, OOD={agg_a['ols_free_int']['ood_rmse']['mean']:.4g}) | "
            f"Adam-free(|b|/y={agg_a['fixed_adam_free']['abs_b_eff_over_ytr_mean']['mean']*100:5.2f}%, OOD={agg_a['fixed_adam_free']['ood_rmse']['mean']:.4g}) | "
            f"Adam-BN(|b|/y={agg_a['fixed_adam_bn']['abs_b_eff_over_ytr_mean']['mean']*100:5.2f}%, OOD={agg_a['fixed_adam_bn']['ood_rmse']['mean']:.4g}) | "
            f"Adam-0(OOD={agg_a['fixed_adam_zero']['ood_rmse']['mean']:.4g})",
            flush=True,
        )

    out_p = ROOT / "results_table_inputs" / args.out
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s. Wrote {out_p} ({out_p.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
