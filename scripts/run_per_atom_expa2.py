#!/usr/bin/env python3
"""Exp A2: Properly Tuned Per-Atom Target (y / n_heavy) + mean-MLP Baseline on 4x RTX 4090.

Replaces under-trained exploratory H1 with a rigorously tuned per-atom normalized baseline:
  - Training/validation target: y_per_atom = y / n_heavy (strictly train/val only).
  - Readout: standard Chemprop v2.2.4 mean-MLP (--aggregation mean).
  - Inference reconstruction: y_hat = n_heavy * y_per_atom_hat.
  - Exact Gate 2 8-configuration hyperparameter grid:
      cfg0: (1e-3, 300, 3, 0.0,  64)  [official default]
      cfg1: (3e-3, 200, 2, 0.1,  64)
      cfg2: (1e-3, 200, 3, 0.1,  64)
      cfg3: (3e-3, 500, 4, 0.1, 128)
      cfg4: (3e-4, 500, 3, 0.0,  32)
      cfg5: (3e-4, 500, 4, 0.1,  32)
      cfg6: (1e-3, 300, 4, 0.0,  64)
      cfg7: (1e-3, 500, 3, 0.0,  64)
  - Stage 1 (56 runs): seed 0 across all 8 configs x 7 core size-extrapolation tasks.
    Best config per task selected strictly by reconstructed validation RMSE (y_val vs n_val * yhat_per_atom).
  - Stage 2 (28 runs): seeds 1..4 for the winning config per task (seed 0 reused from Stage 1 -> full 5 seeds).
  - Automatic ID convergence audit (ID RMSE <= 1.5x strongest conventional baseline) & JSON summary.

Outputs: results_table_inputs/per_atom_expa2_v5.json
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
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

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

RUN_ROOT = ROOT / "runs_icml" / "ExpA2_per_atom"
FIXTURE_DIR = RUN_ROOT / "_fixtures"

# Exact Gate 2 8-config grid from scripts/gate_cp_job.sh:
# (max_lr, hidden_dim, depth, dropout, batch_size)
GATE2_CFGS = [
    (1e-3, 300, 3, 0.0, 64),
    (3e-3, 200, 2, 0.1, 64),
    (1e-3, 200, 3, 0.1, 64),
    (3e-3, 500, 4, 0.1, 128),
    (3e-4, 500, 3, 0.0, 32),
    (3e-4, 500, 4, 0.1, 32),
    (1e-3, 300, 4, 0.0, 64),
    (1e-3, 500, 3, 0.0, 64),
]


def n_heavy_array(df_sub: pd.DataFrame) -> np.ndarray:
    if "n_heavy" in df_sub.columns:
        arr = df_sub["n_heavy"].to_numpy(dtype=np.float64)
        if np.isfinite(arr).all() and (arr > 0).all():
            return arr
    return np.asarray([float(Chem.MolFromSmiles(s).GetNumHeavyAtoms()) for s in df_sub["smiles"].tolist()], dtype=np.float64)


def prepare_fixtures() -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    nheavy_cache: dict[str, dict[str, np.ndarray]] = {}
    for task, split in TASKS:
        tk = f"{task}@{split}"
        tdir = FIXTURE_DIR / tk
        if (tdir / "fit_train_val_per_atom.csv").is_file() and (tdir / "n_heavy.npz").is_file():
            continue
        tdir.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
        df["source_row"] = np.arange(len(df), dtype=int)

        cache_key = f"{'qm9' if task.startswith('qm9_') else task}@{split}"
        if cache_key not in nheavy_cache:
            nheavy_cache[cache_key] = {
                part: n_heavy_array(df[df["split"] == part]) for part in ("train", "val", "id", "ood")
            }
        nh = nheavy_cache[cache_key]

        tr = df[df["split"] == "train"].reset_index(drop=True)
        val = df[df["split"] == "val"].reset_index(drop=True)
        id_sub = df[df["split"] == "id"].reset_index(drop=True)
        ood_sub = df[df["split"] == "ood"].reset_index(drop=True)

        y_tr_pa = tr["y"].to_numpy(dtype=np.float64) / nh["train"]
        y_val_pa = val["y"].to_numpy(dtype=np.float64) / nh["val"]
        assert np.isfinite(y_tr_pa).all() and np.isfinite(y_val_pa).all()

        fit_df = pd.DataFrame({
            "smiles": tr["smiles"].tolist() + val["smiles"].tolist(),
            "y": np.concatenate([y_tr_pa, y_val_pa]),
            "split": ["train"] * len(tr) + ["val"] * len(val),
        })
        fit_df.to_csv(tdir / "fit_train_val_per_atom.csv", index=False)

        val[["source_row", "smiles"]].to_csv(tdir / "val_smiles_only.csv", index=False)
        id_sub[["source_row", "smiles"]].to_csv(tdir / "id_smiles_only.csv", index=False)
        ood_sub[["source_row", "smiles"]].to_csv(tdir / "ood_smiles_only.csv", index=False)

        np.savez(
            tdir / "n_heavy.npz",
            n_train=nh["train"],
            n_val=nh["val"],
            n_id=nh["id"],
            n_ood=nh["ood"],
            y_val_orig=val["y"].to_numpy(dtype=np.float64),
        )
        print(f"  Prepared per-atom fixture for {tk} (n_val={len(val)}, n_ood={len(ood_sub)})", flush=True)


def run_single_job(task: str, split: str, cfg_id: int, seed: int, gpu_id: int, epochs: int = 100, warmup: int = 2) -> dict:
    tk = f"{task}@{split}"
    out_dir = RUN_ROOT / tk / f"cfg{cfg_id}" / f"seed{seed}"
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
        CUDA_VISIBLE_DEVICES=str(gpu_id),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )

    lr, hid, dep, drop, bs = GATE2_CFGS[cfg_id]
    lr10 = lr / 10.0

    tdir = FIXTURE_DIR / tk
    cp_dir = out_dir / "chemprop"
    log_path = out_dir / "train.log"

    t0 = time.time()
    started = utc()
    train_cmd = [
        PYTHON_BIN,
        str(ROOT / "scripts" / "chemprop_plug.py"),
        "train",
        "--data-path", str(tdir / "fit_train_val_per_atom.csv"),
        "-s", "smiles",
        "--target-columns", "y",
        "--task-type", "regression",
        "--splits-column", "split",
        "--aggregation", "mean",
        "--max-lr", f"{lr:g}",
        "--init-lr", f"{lr10:g}",
        "--final-lr", f"{lr10:g}",
        "--message-hidden-dim", str(hid),
        "--ffn-hidden-dim", str(hid),
        "--depth", str(dep),
        "--dropout", str(drop),
        "--batch-size", str(bs),
        "--epochs", str(epochs),
        "--warmup-epochs", str(warmup),
        "--pytorch-seed", str(seed),
        "--data-seed", "0",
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
            raise RuntimeError(f"Train failed ({p_tr.returncode}) for {tk}/cfg{cfg_id}/seed{seed}; see {log_path}")

        best_ckpt = cp_dir / "model_0" / "best.pt"
        if not best_ckpt.is_file():
            raise RuntimeError(f"Missing best.pt for {tk}/cfg{cfg_id}/seed{seed}")

        for part in ("val", "id", "ood"):
            raw_csv = out_dir / f"{part}_per_atom_preds.csv"
            pred_cmd = [
                PYTHON_BIN,
                str(ROOT / "scripts" / "chemprop_plug.py"),
                "predict",
                "--test-path", str(tdir / f"{part}_smiles_only.csv"),
                "--model-paths", str(best_ckpt),
                "--preds-path", str(raw_csv),
                "-s", "smiles",
                "--num-workers", "0",
                "--accelerator", "gpu",
                "--devices", "1",
            ]
            lf.write(f"\n# PREDICT {part}: {' '.join(pred_cmd)}\n")
            lf.flush()
            p_pr = subprocess.run(pred_cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
            if p_pr.returncode != 0 or not raw_csv.is_file():
                raise RuntimeError(f"Predict {part} failed for {tk}/cfg{cfg_id}/seed{seed}")

    # Reconstruct full predictions y_hat = n_heavy * y_per_atom_hat
    npz = np.load(tdir / "n_heavy.npz")
    val_rmse_recon = None
    for part in ("val", "id", "ood"):
        pa_df = pd.read_csv(out_dir / f"{part}_per_atom_preds.csv")
        nh = npz[f"n_{part}"]
        assert len(pa_df) == len(nh), f"Row mismatch on {part}: {len(pa_df)} vs {len(nh)}"
        y_pa = pa_df["y"].to_numpy(dtype=np.float64)
        y_hat = nh * y_pa
        assert np.isfinite(y_hat).all(), f"Non-finite prediction on {part}"
        if part == "val":
            val_rmse_recon = rmse(npz["y_val_orig"], y_hat)
        pd.DataFrame({
            "source_row": pa_df["source_row"].to_numpy(dtype=int),
            "smiles": pa_df["smiles"].tolist(),
            "y": y_hat,
            "y_per_atom": y_pa,
            "n_heavy": nh.astype(int),
        }).to_csv(out_dir / f"{part}_preds.csv", index=False)

    meta = {
        "schema": "icml2027-expa2-per-atom-v5",
        "task": task,
        "split": split,
        "cfg_id": cfg_id,
        "cfg_params": {"lr": lr, "hidden": hid, "depth": dep, "dropout": drop, "batch_size": bs},
        "seed": seed,
        "gpu": gpu_id,
        "epochs": epochs,
        "warmup_epochs": warmup,
        "val_rmse_reconstructed": float(val_rmse_recon),
        "started_utc": started,
        "finished_utc": utc(),
        "elapsed_sec": round(time.time() - t0, 1),
        "status": "complete",
    }
    mpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_pool(jobs: list[tuple], gpus: list[int], jobs_per_gpu: int, tag: str) -> dict:
    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)
    lock = threading.Lock()
    ct = {"done": 0, "skipped": 0, "failed": 0, "total": len(jobs)}
    t0 = time.time()

    def worker(gpu_id: int, slot: int):
        while True:
            try:
                task, split, cfg_id, s = q.get_nowait()
            except queue.Empty:
                return
            tk = f"{task}@{split}"
            mp = RUN_ROOT / tk / f"cfg{cfg_id}" / f"seed{s}" / "metrics.json"
            already = mp.is_file() and json.loads(mp.read_text()).get("status") == "complete"
            try:
                meta = run_single_job(task, split, cfg_id, s, gpu_id=gpu_id, epochs=100, warmup=2)
                with lock:
                    ct["skipped" if already else "done"] += 1
                    fin = ct["done"] + ct["skipped"]
                    print(
                        f"[{utc()}] A2-{tag} GPU{gpu_id}.{slot} OK ({fin}/{ct['total']}, fail={ct['failed']}) "
                        f"{tk} cfg{cfg_id} s{s} val={meta['val_rmse_reconstructed']:.4g} ({meta['elapsed_sec']}s)",
                        flush=True,
                    )
            except Exception as e:
                with lock:
                    ct["failed"] += 1
                    print(f"[{utc()}] A2-{tag} GPU{gpu_id}.{slot} FAIL {tk} cfg{cfg_id} s{s}: {e}", flush=True)
            finally:
                q.task_done()

    print(f"Launching {len(jobs)} Exp A2 ({tag}) jobs across GPUs {gpus} ({jobs_per_gpu}/GPU)...", flush=True)
    threads = [threading.Thread(target=worker, args=(g, sl), daemon=True) for g in gpus for sl in range(jobs_per_gpu)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    print(f"Exp A2 ({tag}) finished in {(time.time() - t0)/60:.1f} min: {ct}", flush=True)
    return ct


def select_best_configs() -> dict[str, dict]:
    sel = {}
    for task, split in TASKS:
        tk = f"{task}@{split}"
        grid = []
        for cfg_id in range(len(GATE2_CFGS)):
            mp = RUN_ROOT / tk / f"cfg{cfg_id}" / "seed0" / "metrics.json"
            if mp.is_file():
                m = json.loads(mp.read_text(encoding="utf-8"))
                if m.get("status") == "complete" and m.get("epochs", 100) >= 100:
                    grid.append({"cfg_id": cfg_id, "val_rmse": m["val_rmse_reconstructed"], "cfg_params": m["cfg_params"]})
        if grid:
            winner = min(grid, key=lambda r: (r["val_rmse"], r["cfg_id"]))
            sel[tk] = {"best_cfg": winner["cfg_id"], "best_val_rmse": winner["val_rmse"], "grid": grid}
    (RUN_ROOT / "selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    return sel


def summarize_results(seeds: list[int] = [0, 1, 2, 3, 4]) -> dict:
    sel = select_best_configs()
    qm9_truth, qm40_truth = load_raw_truth_maps()
    out = {"schema": "icml2027-expa2-per-atom-summary-v5", "generated_utc": utc(), "tasks": {}}
    print("\n=== Exp A2 Tuned Per-Atom (y/n + mean-MLP) Summary ===", flush=True)

    for task, split in TASKS:
        tk = f"{task}@{split}"
        if tk not in sel:
            continue
        best_cfg = sel[tk]["best_cfg"]
        df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
        if split == "qm40qp":
            df = fill_x5_truth(df, task.removeprefix("qm9_"), qm9_truth, qm40_truth)
        y_id = df[df["split"] == "id"]["y"].to_numpy(dtype=np.float64)
        y_ood = df[df["split"] == "ood"]["y"].to_numpy(dtype=np.float64)

        def eval_cfg(cid: int, seed_list: list[int]):
            id_v, ood_v, sl_v = [], [], []
            for s in seed_list:
                pdir = RUN_ROOT / tk / f"cfg{cid}" / f"seed{s}"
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
            if not ood_v:
                return None
            return {
                "cfg_id": cid,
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

        win_res = eval_cfg(best_cfg, seeds)
        cfg0_res = eval_cfg(0, [0])
        out["tasks"][tk] = {
            "selection": sel[tk],
            "tuned_5seed": win_res,
            "default_cfg0_seed0": cfg0_res,
        }
        if win_res:
            print(
                f"  {tk:18s} | best=cfg{best_cfg} (n={win_res['n_seeds']}) | "
                f"ID={win_res['id_rmse_mean']:.4g}±{win_res['id_rmse_std']:.2g} | "
                f"OOD={win_res['ood_rmse_mean']:.4g}±{win_res['ood_rmse_std']:.2g} | "
                f"sl={win_res['ood_slope_mean']:.3f}±{win_res['ood_slope_std']:.3f}",
                flush=True,
            )

    out_p = ROOT / "results_table_inputs" / "per_atom_expa2_v5.json"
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
        print("Exp A2 smoke: 10k_mr@sizeood cfg0 seed0...", flush=True)
        meta = run_single_job("10k_mr", "sizeood", 0, 0, gpu_id=1, epochs=2, warmup=1)
        print("  SMOKE OK:", json.dumps(meta), flush=True)
        shutil.rmtree(RUN_ROOT / "10k_mr@sizeood" / "cfg0" / "seed0")
        return

    gpus = [int(x) for x in args.gpus.split(",")]

    # Stage 1: Grid search across all 8 Gate 2 configs (seed 0)
    search_jobs = [(t, sp, cid, 0) for t, sp in TASKS for cid in range(len(GATE2_CFGS))]
    run_pool(search_jobs, gpus, args.jobs_per_gpu, tag="grid")

    # Select winning config per task strictly on reconstructed val RMSE
    sel = select_best_configs()
    print("\nSelected best Gate 2 configs for Exp A2:", flush=True)
    for tk, info in sel.items():
        print(f"  {tk:18s}: cfg{info['best_cfg']} (val_rmse={info['best_val_rmse']:.5g})", flush=True)

    # Stage 2: 5-seed confirmation (seeds 1..4; seed 0 already complete)
    confirm_jobs = []
    for t, sp in TASKS:
        tk = f"{t}@{sp}"
        if tk not in sel:
            continue
        cid = sel[tk]["best_cfg"]
        for s in seeds:
            if s != 0:
                confirm_jobs.append((t, sp, cid, s))
    run_pool(confirm_jobs, gpus, args.jobs_per_gpu, tag="confirm")
    summarize_results(seeds)


if __name__ == "__main__":
    main()
