#!/usr/bin/env python3
"""Exp C2: BatchNorm / LayerNorm / Zero-Intercept Role Ablation on 4x RTX 4090.

Tests the exact role of normalization and intercept in post-aggregation linear readouts across
the 7 core size-extrapolation benchmarks (4 @sizeood + 3 QM9->QM40 @qm40qp, 3 seeds 0..2 = 63 runs):
  1. sum_linear        : --aggregation sum --ffn-num-layers 0 (no BN, affine with intercept b)
  2. sum_ln_linear     : --aggregation sum_ln --ffn-num-layers 0 (LayerNorm + linear; non-affine!)
  3. sum_linear_nobias : --aggregation sum --ffn-num-layers 0 + EXPC2_ZERO_INTERCEPT=1 (strict f(0)=0)

Compared directly against existing 5-seed sum-BN-linear, sum-MLP, and mean-MLP.
Outputs: results_table_inputs/norm_ablation_expc2_v5.json
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_delta_learning_expa1 import (  # noqa: E402
    PYTHON_BIN,
    TASKS,
    fill_x5_truth,
    load_raw_truth_maps,
    ols_slope,
    rmse,
    utc,
)

RUN_ROOT = ROOT / "runs_icml" / "ExpC2_norm"
FIXTURE_DIR = RUN_ROOT / "_fixtures"

VARIANTS = {
    "sum_linear": (["--aggregation", "sum", "--ffn-num-layers", "0"], {}),
    "sum_ln_linear": (["--aggregation", "sum_ln", "--ffn-num-layers", "0"], {}),
    "sum_linear_nobias": (["--aggregation", "sum", "--ffn-num-layers", "0"], {"EXPC2_ZERO_INTERCEPT": "1"}),
}


def prepare_fixtures() -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for task, split in TASKS:
        tk = f"{task}@{split}"
        tdir = FIXTURE_DIR / tk
        if (tdir / "fit_train_val.csv").is_file() and (tdir / "ood_smiles_only.csv").is_file():
            continue
        tdir.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
        df["source_row"] = np.arange(len(df), dtype=int)
        tr = df[df["split"] == "train"]
        val = df[df["split"] == "val"]
        fit_df = pd.DataFrame({
            "smiles": tr["smiles"].tolist() + val["smiles"].tolist(),
            "y": np.concatenate([tr["y"].to_numpy(dtype=np.float64), val["y"].to_numpy(dtype=np.float64)]),
            "split": ["train"] * len(tr) + ["val"] * len(val),
        })
        assert np.isfinite(fit_df["y"].to_numpy()).all()
        fit_df.to_csv(tdir / "fit_train_val.csv", index=False)
        df[df["split"] == "id"][["source_row", "smiles"]].to_csv(tdir / "id_smiles_only.csv", index=False)
        df[df["split"] == "ood"][["source_row", "smiles"]].to_csv(tdir / "ood_smiles_only.csv", index=False)


def run_single_job(task: str, split: str, variant: str, seed: int, gpu_id: int, epochs: int = 100, warmup: int = 2) -> dict:
    tk = f"{task}@{split}"
    out_dir = RUN_ROOT / tk / variant / f"seed{seed}"
    mpath = out_dir / "metrics.json"
    if mpath.is_file():
        try:
            prev = json.loads(mpath.read_text(encoding="utf-8"))
            if prev.get("status") == "complete" and prev.get("epochs") == epochs:
                return prev
        except Exception:
            pass

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    caches = {}
    for var, child in (
        ("TMPDIR", "tmp"), ("XDG_CACHE_HOME", "cache"), ("MPLCONFIGDIR", "mpl"),
        ("TORCH_HOME", "torch"), ("CUDA_CACHE_PATH", "cuda-cache"), ("TRITON_CACHE_DIR", "triton"),
    ):
        p = out_dir / child
        p.mkdir(exist_ok=True)
        caches[var] = str(p)

    flags, extra_env = VARIANTS[variant]
    env = dict(
        os.environ,
        **caches,
        **extra_env,
        CUDA_VISIBLE_DEVICES=str(gpu_id),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )

    tdir = FIXTURE_DIR / tk
    cp_dir = out_dir / "chemprop"
    log_path = out_dir / "train.log"

    t0 = time.time()
    started = utc()
    train_cmd = [
        PYTHON_BIN,
        str(ROOT / "scripts" / "expc2_plug.py"),
        "train",
        "--data-path", str(tdir / "fit_train_val.csv"),
        "-s", "smiles",
        "--target-columns", "y",
        "--task-type", "regression",
        "--splits-column", "split",
        "--epochs", str(epochs),
        "--warmup-epochs", str(warmup),
        "--pytorch-seed", str(seed),
        "--data-seed", "0",
        "--batch-size", "64",
        "--num-workers", "0",
        "--accelerator", "gpu",
        "--devices", "1",
        "--save-dir", str(cp_dir),
        *flags,
    ]

    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(f"# CMD: {' '.join(train_cmd)}\n# GPU: {gpu_id} START: {started}\n\n")
        lf.flush()
        p_tr = subprocess.run(train_cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
        if p_tr.returncode != 0:
            raise RuntimeError(f"Train failed ({p_tr.returncode}) for {tk}/{variant}/seed{seed}; see {log_path}")

        best_ckpt = cp_dir / "model_0" / "best.pt"
        if not best_ckpt.is_file():
            raise RuntimeError(f"Missing best.pt for {tk}/{variant}/seed{seed}")

        for part in ("id", "ood"):
            pred_csv = out_dir / f"{part}_preds.csv"
            pred_cmd = [
                PYTHON_BIN,
                str(ROOT / "scripts" / "expc2_plug.py"),
                "predict",
                "--test-path", str(tdir / f"{part}_smiles_only.csv"),
                "--model-paths", str(best_ckpt),
                "--preds-path", str(pred_csv),
                "-s", "smiles",
                "--num-workers", "0",
                "--accelerator", "gpu",
                "--devices", "1",
            ]
            lf.write(f"\n# PREDICT {part}: {' '.join(pred_cmd)}\n")
            lf.flush()
            p_pr = subprocess.run(pred_cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
            if p_pr.returncode != 0 or not pred_csv.is_file():
                raise RuntimeError(f"Predict {part} failed for {tk}/{variant}/seed{seed}")

    # Verify zero intercept when applicable
    zero_val = None
    if variant == "sum_linear_nobias":
        import expc2_plug  # noqa: F401
        from chemprop.models import MPNN
        m = MPNN.load_from_file(best_ckpt, map_location="cpu").eval()
        with torch.no_grad():
            zero_val = float(m.predictor(torch.zeros(1, 300)).item())
        assert abs(zero_val) < 1e-4, f"Zero-intercept check failed: f(0)={zero_val}"

    meta = {
        "schema": "icml2027-expc2-norm-v5",
        "task": task,
        "split": split,
        "variant": variant,
        "seed": seed,
        "gpu": gpu_id,
        "epochs": epochs,
        "warmup_epochs": warmup,
        "f_zero_check": zero_val,
        "started_utc": started,
        "finished_utc": utc(),
        "elapsed_sec": round(time.time() - t0, 1),
        "status": "complete",
    }
    mpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def summarize_results(seeds: list[int] = [0, 1, 2]) -> dict:
    qm9_truth, qm40_truth = load_raw_truth_maps()
    out = {"schema": "icml2027-expc2-norm-summary-v5", "generated_utc": utc(), "tasks": {}}
    print("\n=== Exp C2 Norm / Intercept Ablation Summary ===", flush=True)
    for task, split in TASKS:
        tk = f"{task}@{split}"
        df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
        if split == "qm40qp":
            df = fill_x5_truth(df, task.removeprefix("qm9_"), qm9_truth, qm40_truth)
        y_id = df[df["split"] == "id"]["y"].to_numpy(dtype=np.float64)
        y_ood = df[df["split"] == "ood"]["y"].to_numpy(dtype=np.float64)

        t_res = {}
        for var in VARIANTS:
            id_vals, ood_vals, sl_vals = [], [], []
            for s in seeds:
                pdir = RUN_ROOT / tk / var / f"seed{s}"
                if not (pdir / "metrics.json").is_file():
                    continue
                m = json.loads((pdir / "metrics.json").read_text(encoding="utf-8"))
                if m.get("status") != "complete" or m.get("epochs", 100) < 100:
                    continue
                yp_id = pd.read_csv(pdir / "id_preds.csv")["y"].to_numpy(dtype=np.float64)
                yp_ood = pd.read_csv(pdir / "ood_preds.csv")["y"].to_numpy(dtype=np.float64)
                id_vals.append(rmse(y_id, yp_id))
                ood_vals.append(rmse(y_ood, yp_ood))
                sl_vals.append(ols_slope(y_ood, yp_ood))
            if ood_vals:
                t_res[var] = {
                    "n_seeds": len(ood_vals),
                    "id_rmse_mean": float(np.mean(id_vals)),
                    "id_rmse_std": float(np.std(id_vals, ddof=1)) if len(id_vals) > 1 else 0.0,
                    "ood_rmse_mean": float(np.mean(ood_vals)),
                    "ood_rmse_std": float(np.std(ood_vals, ddof=1)) if len(ood_vals) > 1 else 0.0,
                    "ood_slope_mean": float(np.mean(sl_vals)),
                    "ood_slope_std": float(np.std(sl_vals, ddof=1)) if len(sl_vals) > 1 else 0.0,
                    "id_values": id_vals,
                    "ood_values": ood_vals,
                    "slope_values": sl_vals,
                }
        out["tasks"][tk] = t_res
        parts = [
            f"{v}={t_res[v]['ood_rmse_mean']:.4g}±{t_res[v]['ood_rmse_std']:.2g}(sl={t_res[v]['ood_slope_mean']:.2f})"
            for v in VARIANTS if v in t_res
        ]
        print(f"  {tk:18s} | " + " | ".join(parts), flush=True)

    out_p = ROOT / "results_table_inputs" / "norm_ablation_expc2_v5.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_p}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--jobs-per-gpu", type=int, default=2)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    prepare_fixtures()
    seeds = [int(x) for x in args.seeds.split(",")]
    if args.summarize_only:
        summarize_results(seeds)
        return

    if args.smoke:
        for var in ("sum_ln_linear", "sum_linear_nobias"):
            print(f"Exp C2 smoke: 10k_mr@sizeood {var} seed0...", flush=True)
            meta = run_single_job("10k_mr", "sizeood", var, 0, gpu_id=0, epochs=2, warmup=1)
            print("  SMOKE OK:", json.dumps(meta), flush=True)
            shutil.rmtree(RUN_ROOT / "10k_mr@sizeood" / var / "seed0")
        return

    gpus = [int(x) for x in args.gpus.split(",")]
    jobs = [(t, sp, var, s) for t, sp in TASKS for var in ("sum_linear", "sum_ln_linear", "sum_linear_nobias") for s in seeds]
    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)

    lock = threading.Lock()
    ct = {"done": 0, "skipped": 0, "failed": 0, "total": len(jobs)}
    t0 = time.time()

    def worker(gpu_id: int, slot: int):
        while True:
            try:
                t, sp, var, s = q.get_nowait()
            except queue.Empty:
                return
            tk = f"{t}@{sp}"
            mp = RUN_ROOT / tk / var / f"seed{s}" / "metrics.json"
            already = mp.is_file() and json.loads(mp.read_text()).get("status") == "complete"
            try:
                meta = run_single_job(t, sp, var, s, gpu_id=gpu_id, epochs=100, warmup=2)
                with lock:
                    ct["skipped" if already else "done"] += 1
                    fin = ct["done"] + ct["skipped"]
                    print(f"[{utc()}] C2 GPU{gpu_id}.{slot} OK ({fin}/{ct['total']}, fail={ct['failed']}) {tk} {var} s{s} ({meta['elapsed_sec']}s)", flush=True)
            except Exception as e:
                with lock:
                    ct["failed"] += 1
                    print(f"[{utc()}] C2 GPU{gpu_id}.{slot} FAIL {tk} {var} s{s}: {e}", flush=True)
            finally:
                q.task_done()

    print(f"Launching {len(jobs)} Exp C2 jobs across GPUs {gpus} ({args.jobs_per_gpu}/GPU)...", flush=True)
    threads = [threading.Thread(target=worker, args=(g, sl), daemon=True) for g in gpus for sl in range(args.jobs_per_gpu)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    print(f"\nExp C2 finished in {(time.time() - t0)/60:.1f} min: {ct}", flush=True)
    summarize_results(seeds)


if __name__ == "__main__":
    main()
