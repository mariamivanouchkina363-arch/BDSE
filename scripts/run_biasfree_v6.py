#!/usr/bin/env python3
"""EXP-V6-T1 (Chemprop): Bias-Free 1-Positively-Homogeneous sum-MLP on 4x RTX 4090.

Matches official ICML X4/X5-Qp Chemprop v2.2.4 hyperparameters identically (width 300, depth 3,
1-hidden-layer 300-unit ReLU FFN, 100 epochs, 5 seeds 0..4), ONLY removing post-summation biases
and fixing the output intercept so f(0)=0 and f(c*z)=c*f(z) for all c >= 0.

Tasks (7 core size-extrapolation benchmarks x 5 seeds = 35 runs):
  - 4 within-dataset size splits (@sizeood): qm9_alpha, qm9_cv, qm9_zpve, 10k_mr
  - 3 cross-source QM9->QM40 transfers (@qm40qp): qm9_alpha, qm9_cv, qm9_zpve

Usage:
  Smoke test (2 epochs, 1 run on GPU 0):
    python scripts/run_biasfree_v6.py --smoke
  Full 35-run launch:
    python scripts/run_biasfree_v6.py --gpus 0,1,2,3 --jobs-per-gpu 2
  Summarize only:
    python scripts/run_biasfree_v6.py --summarize-only

Outputs: results_table_inputs/biasfree_chemprop_v6.json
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
from pathlib import Path

import numpy as np
import pandas as pd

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
from run_norm_ablation_expc2 import FIXTURE_DIR as C2_FIXTURE_DIR, prepare_fixtures  # noqa: E402

RUN_ROOT = ROOT / "runs_icml" / "ExpV6_biasfree_cp"
VARIANT = "bias_free_sum_mlp"


def run_single_job(task: str, split: str, seed: int, gpu_id: int, epochs: int = 100, warmup: int = 2) -> dict:
    tk = f"{task}@{split}"
    out_dir = RUN_ROOT / tk / VARIANT / f"seed{seed}"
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

    env = dict(
        os.environ,
        **caches,
        EXPV6_BIAS_FREE_MLP="1",
        CUDA_VISIBLE_DEVICES=str(gpu_id),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )

    tdir = C2_FIXTURE_DIR / tk
    cp_dir = out_dir / "chemprop"
    log_path = out_dir / "train.log"

    t0 = time.time()
    started = utc()
    train_cmd = [
        PYTHON_BIN,
        str(ROOT / "scripts" / "exp_v6_biasfree_plug.py"),
        "train",
        "--data-path", str(tdir / "fit_train_val.csv"),
        "-s", "smiles",
        "--target-columns", "y",
        "--task-type", "regression",
        "--splits-column", "split",
        "--aggregation", "sum",
        "--ffn-num-layers", "1",
        "--epochs", str(epochs),
        "--warmup-epochs", str(warmup),
        "--pytorch-seed", str(seed),
        "--data-seed", "0",
        "--batch-size", "64",
        "--num-workers", "0",
        "--accelerator", "gpu",
        "--devices", "1",
        "--save-dir", str(cp_dir),
    ]

    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(f"# CMD: {' '.join(train_cmd)}\n# GPU: {gpu_id} START: {started}\n\n")
        lf.flush()
        p_tr = subprocess.run(train_cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
        if p_tr.returncode != 0:
            raise RuntimeError(f"Train failed ({p_tr.returncode}) for {tk}/{VARIANT}/seed{seed}; see {log_path}")

        best_ckpt = cp_dir / "model_0" / "best.pt"
        if not best_ckpt.is_file():
            raise RuntimeError(f"Missing best.pt for {tk}/{VARIANT}/seed{seed}")

        for part in ("id", "ood"):
            pred_csv = out_dir / f"{part}_preds.csv"
            pred_cmd = [
                PYTHON_BIN,
                str(ROOT / "scripts" / "exp_v6_biasfree_plug.py"),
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
                raise RuntimeError(f"Predict {part} failed for {tk}/{VARIANT}/seed{seed}")

    # Strict numerical homogeneity verification: f(0)==0 and f(2z)==2f(z)
    import exp_v6_biasfree_plug  # noqa: E402
    from chemprop.models import MPNN  # noqa: E402

    m = MPNN.load_from_file(best_ckpt, map_location="cpu").eval()
    hchk = exp_v6_biasfree_plug.verify_homogeneity(m, d_h=300)
    assert abs(hchk["f_zero"]) < 1e-4, f"f(0) check failed: {hchk}"
    assert hchk["homogeneity_rel_err_2x"] < 1e-4, f"f(2z)=2f(z) check failed: {hchk}"

    meta = {
        "schema": "icml2027-expv6-t1-biasfree-cp",
        "task": task,
        "split": split,
        "variant": VARIANT,
        "seed": seed,
        "gpu": gpu_id,
        "epochs": epochs,
        "warmup_epochs": warmup,
        "homogeneity_check": hchk,
        "started_utc": started,
        "finished_utc": utc(),
        "elapsed_sec": round(time.time() - t0, 1),
        "status": "complete",
    }
    mpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def summarize_results(seeds: list[int] = [0, 1, 2, 3, 4]) -> dict:
    qm9_truth, qm40_truth = load_raw_truth_maps()
    out = {"schema": "icml2027-expv6-t1-biasfree-cp-summary", "generated_utc": utc(), "tasks": {}}
    print("\n=== EXP-V6-T1 Chemprop Bias-Free 1-Homogeneous sum-MLP Summary ===", flush=True)
    for task, split in TASKS:
        tk = f"{task}@{split}"
        df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
        if split == "qm40qp":
            df = fill_x5_truth(df, task.removeprefix("qm9_"), qm9_truth, qm40_truth)
        y_id = df[df["split"] == "id"]["y"].to_numpy(dtype=np.float64)
        y_ood = df[df["split"] == "ood"]["y"].to_numpy(dtype=np.float64)

        id_v, ood_v, sl_v = [], [], []
        for s in seeds:
            pdir = RUN_ROOT / tk / VARIANT / f"seed{s}"
            if not (pdir / "metrics.json").is_file():
                continue
            m = json.loads((pdir / "metrics.json").read_text(encoding="utf-8"))
            if m.get("status") != "complete" or m.get("epochs", 100) < 100:
                continue
            yp_id = pd.read_csv(pdir / "id_preds.csv")["y"].to_numpy(dtype=np.float64)
            yp_ood = pd.read_csv(pdir / "ood_preds.csv")["y"].to_numpy(dtype=np.float64)
            id_v.append(rmse(y_id, yp_id))
            ood_v.append(rmse(y_ood, yp_ood))
            sl_v.append(ols_slope(y_ood, yp_ood))
        if ood_v:
            rec = {
                "n_seeds": len(ood_v),
                "id_rmse_mean": float(np.mean(id_v)),
                "id_rmse_std": float(np.std(id_v, ddof=1)) if len(id_v) > 1 else 0.0,
                "ood_rmse_mean": float(np.mean(ood_v)),
                "ood_rmse_std": float(np.std(ood_v, ddof=1)) if len(ood_v) > 1 else 0.0,
                "ood_slope_mean": float(np.mean(sl_v)),
                "ood_slope_std": float(np.std(sl_v, ddof=1)) if len(sl_v) > 1 else 0.0,
                "id_values": id_v,
                "ood_values": ood_v,
                "slope_values": sl_v,
            }
            out["tasks"][tk] = {VARIANT: rec}
            print(
                f"  {tk:18s} | ID={rec['id_rmse_mean']:.4g}±{rec['id_rmse_std']:.2g} | "
                f"OOD={rec['ood_rmse_mean']:.4g}±{rec['ood_rmse_std']:.2g} | "
                f"slope={rec['ood_slope_mean']:.3f}±{rec['ood_slope_std']:.3f} (n={rec['n_seeds']})",
                flush=True,
            )

    out_p = ROOT / "results_table_inputs" / "biasfree_chemprop_v6.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_p}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--jobs-per-gpu", type=int, default=2)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    prepare_fixtures()
    seeds = [int(x) for x in args.seeds.split(",")]
    if args.summarize_only:
        summarize_results(seeds)
        return

    if args.smoke:
        print("EXP-V6-T1 Chemprop smoke: 10k_mr@sizeood bias_free_sum_mlp seed0 (2 epochs)...", flush=True)
        meta = run_single_job("10k_mr", "sizeood", 0, gpu_id=0, epochs=2, warmup=1)
        print("  SMOKE OK:", json.dumps(meta), flush=True)
        shutil.rmtree(RUN_ROOT / "10k_mr@sizeood" / VARIANT / "seed0")
        return

    gpus = [int(x) for x in args.gpus.split(",")]
    jobs = [(t, sp, s) for t, sp in TASKS for s in seeds]
    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)

    lock = threading.Lock()
    ct = {"done": 0, "skipped": 0, "failed": 0, "total": len(jobs)}
    t0 = time.time()

    def worker(gpu_id: int, slot: int):
        while True:
            try:
                t, sp, s = q.get_nowait()
            except queue.Empty:
                return
            tk = f"{t}@{sp}"
            mp = RUN_ROOT / tk / VARIANT / f"seed{s}" / "metrics.json"
            already = mp.is_file() and json.loads(mp.read_text()).get("status") == "complete"
            try:
                meta = run_single_job(t, sp, s, gpu_id=gpu_id, epochs=100, warmup=2)
                with lock:
                    ct["skipped" if already else "done"] += 1
                    fin = ct["done"] + ct["skipped"]
                    print(
                        f"[{utc()}] T1-CP GPU{gpu_id}.{slot} OK ({fin}/{ct['total']}, fail={ct['failed']}) "
                        f"{tk} s{s} ({meta['elapsed_sec']}s) f0={meta['homogeneity_check']['f_zero']:.1e}",
                        flush=True,
                    )
            except Exception as e:
                with lock:
                    ct["failed"] += 1
                    print(f"[{utc()}] T1-CP GPU{gpu_id}.{slot} FAIL {tk} s{s}: {e}", flush=True)
            finally:
                q.task_done()

    print(f"Launching {len(jobs)} EXP-V6-T1 (Chemprop bias-free sum-MLP) jobs across GPUs {gpus}...", flush=True)
    threads = [threading.Thread(target=worker, args=(g, sl), daemon=True) for g in gpus for sl in range(args.jobs_per_gpu)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    print(f"\nEXP-V6-T1 (Chemprop) finished in {(time.time() - t0)/60:.1f} min: {ct}", flush=True)
    summarize_results(seeds)


if __name__ == "__main__":
    main()
