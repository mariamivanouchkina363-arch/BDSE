#!/usr/bin/env python3
"""Zero-retrain review probe on saved checkpoints:
1. W5/Q4: Boundary error profile (n=9 ID, n=10, n=11, n=12, all QM40) & boundary jump |f_ridge - f_orig|
   comparing hard size_gated (n>9) vs continuous soft size_gated ramps (W=2, W=3, W=4).
2. Q3: Active ReLU fraction of trained bias_free_sum_mlp on Chemprop vs PyG GINE (QM9->QM40)
   to explain empirically why bias_free_sum_mlp beats sum-BN-linear on Chemprop yet trails it on GINE.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from chemprop.models import MPNN
from run_icml_v6_diagnostics import (
    DEVICE,
    build_dataloaders_for_split,
    extract_features_general,
    fill_x5_truth,
    fit_affine_ridge,
    load_raw_truth_maps,
    rmse,
    ols_slope,
)

qm9_truth, qm40_truth = load_raw_truth_maps()
out = {"w5_boundary_chemprop": {}, "q3_active_relu_chemprop": {}}

# --- Part 1: Chemprop W5 boundary profile & soft gating + Q3 active ReLU of bias_free_sum_mlp ---
for prop in ("alpha", "cv", "zpve"):
    tk = f"qm9_{prop}@qm40qp"
    split_csv = ROOT / "data" / "splits" / f"{tk}.csv"
    df = pd.read_csv(split_csv, low_memory=False)
    df = fill_x5_truth(df, prop, qm9_truth, qm40_truth)
    loaders, meta = build_dataloaders_for_split(split_csv, batch_size=1024)

    y_tr = df[df["split"] == "train"]["y"].to_numpy(dtype=np.float64)
    y_val = df[df["split"] == "val"]["y"].to_numpy(dtype=np.float64)
    y_id = df[df["split"] == "id"]["y"].to_numpy(dtype=np.float64)
    y_ood = df[df["split"] == "ood"]["y"].to_numpy(dtype=np.float64)
    n_tr = meta["train"]["n_heavy"]
    n_id = meta["id"]["n_heavy"]
    n_ood = meta["ood"]["n_heavy"]

    bin_defs = [("id_n9", "id", n_id == 9), ("ood_n10", "ood", n_ood == 10), ("ood_n11", "ood", n_ood == 11), ("ood_n12", "ood", n_ood == 12), ("ood_all", "ood", np.ones(len(n_ood), dtype=bool))]
    counts = {name: int(mask.sum()) for name, _, mask in bin_defs}

    per_seed = []
    for s in range(5):
        ckpt = ROOT / "runs_icml" / "X5-Qp" / tk / "cp_sum" / f"seed{s}" / "chemprop" / "model_0" / "best.pt"
        m = MPNN.load_from_file(ckpt)
        feats = extract_features_general(m, loaders)
        z_tr = feats["train"]["z_raw"].astype(np.float64)
        z_val = feats["val"]["z_raw"].astype(np.float64)
        z_id = feats["id"]["z_raw"].astype(np.float64)
        z_ood = feats["ood"]["z_raw"].astype(np.float64)
        yp_id_orig = feats["id"]["y_pred"].astype(np.float64)
        yp_ood_orig = feats["ood"]["y_pred"].astype(np.float64)

        aff = fit_affine_ridge(z_tr, y_tr, z_val, y_val, z_id, z_ood)
        hi, ho = aff["yp_id"], aff["yp_ood"]

        methods = {
            "orig": (yp_id_orig, yp_ood_orig),
            "ungated_ridge": (hi, ho),
            "hard_size_gate": (yp_id_orig, ho),  # since n_id <= 9 and n_ood >= 10
        }
        for W in (2, 3, 4):
            w_ood = np.clip((n_ood.astype(np.float64) - 9.0) / float(W), 0.0, 1.0)
            methods[f"soft_ramp_W{W}"] = (yp_id_orig, (1.0 - w_ood) * yp_ood_orig + w_ood * ho)

        row = {"jump_n9_mae": float(np.mean(np.abs(hi[n_id == 9] - yp_id_orig[n_id == 9]))),
               "jump_n10_mae": float(np.mean(np.abs(ho[n_ood == 10] - yp_ood_orig[n_ood == 10]))),
               "jump_n11_mae": float(np.mean(np.abs(ho[n_ood == 11] - yp_ood_orig[n_ood == 11]))),
               "bins": {}}
        for mname, (pi, po) in methods.items():
            row["bins"][mname] = {}
            for bname, part, mask in bin_defs:
                yt = y_id[mask] if part == "id" else y_ood[mask]
                yp = pi[mask] if part == "id" else po[mask]
                row["bins"][mname][bname] = rmse(yt, yp)
        per_seed.append(row)

    agg = {"counts": counts,
           "jump_n9_mae": float(np.mean([r["jump_n9_mae"] for r in per_seed])),
           "jump_n10_mae": float(np.mean([r["jump_n10_mae"] for r in per_seed])),
           "jump_n11_mae": float(np.mean([r["jump_n11_mae"] for r in per_seed])),
           "bins": {}}
    for mname in per_seed[0]["bins"]:
        agg["bins"][mname] = {
            bname: {"mean": float(np.mean([r["bins"][mname][bname] for r in per_seed])),
                    "std": float(np.std([r["bins"][mname][bname] for r in per_seed], ddof=1))}
            for bname in per_seed[0]["bins"][mname]
        }
    out["w5_boundary_chemprop"][prop] = agg

    # Active ReLU fraction of Chemprop bias_free_sum_mlp
    act_tr_list, act_ood_list = [], []
    for s in range(5):
        ckpt = ROOT / "runs_icml" / "ExpV6_biasfree_cp" / tk / "bias_free_sum_mlp" / f"seed{s}" / "chemprop" / "model_0" / "best.pt"
        if not ckpt.is_file():
            continue
        m = MPNN.load_from_file(ckpt)
        feats = extract_features_general(m, loaders)
        W1 = m.predictor.ffn[0][0].weight.detach().cpu().numpy().astype(np.float64)
        act_tr_list.append(float(np.mean((feats["train"]["z_raw"].astype(np.float64) @ W1.T) > 0.0)))
        act_ood_list.append(float(np.mean((feats["ood"]["z_raw"].astype(np.float64) @ W1.T) > 0.0)))
    out["q3_active_relu_chemprop"][prop] = {
        "n_seeds": len(act_tr_list),
        "train_mean": float(np.mean(act_tr_list)) if act_tr_list else None,
        "ood_mean": float(np.mean(act_ood_list)) if act_ood_list else None,
    }

out_path = ROOT / "results_table_inputs" / "v6_review_probe_cp.json"
out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
