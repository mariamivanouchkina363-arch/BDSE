#!/usr/bin/env python3
"""Exp D2: Physical Root-Cause Decomposition of QM40 ZPVE vs. Atom-Count Ridge on 4x RTX 4090.

Disentangles two physical/protocol factors behind non-delta neural heads trailing r=0 atom-count
ridge (0.00186 Eh) on QM9->QM40 ZPVE:
  Part 1 (Explicit Hydrogens, --add-h):
    Retrain QM9->QM40 ZPVE with Chemprop native --add-h (passed to BOTH train & predict!) so every
    C-H / N-H / O-H bond is represented explicitly in the molecular graph:
      cp_sum, cp_sumlinbn, cp_addbn x 5 seeds (0..4) = 15 runs.
  Part 2 (Within-QM40 Training Ceiling Progression on fixed n >= 21 OOD set):
    Eliminating cross-source Gaussian 09/16 differences, vary QM40 training size ceiling
    n_max in {13, 15, 18} (vs archived n_max=20) on qm9_zpve@qm40ap, evaluated on the EXACT SAME
    92,365-molecule n >= 21 OOD test set:
      cp_sumlinbn, cp_addbn x 3 seeds (0..2) x 3 ceilings = 18 runs,
    paired with exact r=0 Morgan & explicit-H stoichiometry Ridge fitted on each identical n_max subset.

Total: 33 runs (~2.5 hours on 4x RTX 4090).
Outputs: results_table_inputs/zpve_decomp_expd2_v5.json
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
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from addood.fragments import fragment_counts  # noqa: E402
from run_delta_learning_expa1 import (  # noqa: E402
    ALPHAS,
    PYTHON_BIN,
    fill_x5_truth,
    load_raw_truth_maps,
    ols_slope,
    rmse,
    stoichiometry_matrix,
    utc,
)

RUN_ROOT = ROOT / "runs_icml" / "ExpD2_zpve_decomp"
FIXTURE_DIR = RUN_ROOT / "_fixtures"

READOUT_FLAGS = {
    "cp_sum": ["--aggregation", "sum"],
    "cp_sumlinbn": ["--aggregation", "sum", "--ffn-num-layers", "0", "--batch-norm"],
    "cp_addbn": ["--aggregation", "addsum", "--ffn-num-layers", "0", "--batch-norm"],
}

CEILINGS = (13, 15, 18)


def prepare_fixtures() -> dict:
    """Prepare fixtures for Part 1 (qm9_zpve@qm40qp) and Part 2 (qm9_zpve@qm40ap ceilings)."""
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    ridge_path = FIXTURE_DIR / "ceiling_ridges.json"

    # Part 1: reuse exact qm9_zpve@qm40qp train/val and label-free id/ood SMILES
    p1_dir = FIXTURE_DIR / "qm9_zpve@qm40qp"
    if not (p1_dir / "fit_train_val.csv").is_file():
        p1_dir.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(ROOT / "data" / "splits" / "qm9_zpve@qm40qp.csv", low_memory=False)
        df["source_row"] = np.arange(len(df), dtype=int)
        tr = df[df["split"] == "train"]
        val = df[df["split"] == "val"]
        pd.DataFrame({
            "smiles": tr["smiles"].tolist() + val["smiles"].tolist(),
            "y": np.concatenate([tr["y"].to_numpy(dtype=np.float64), val["y"].to_numpy(dtype=np.float64)]),
            "split": ["train"] * len(tr) + ["val"] * len(val),
        }).to_csv(p1_dir / "fit_train_val.csv", index=False)
        df[df["split"] == "id"][["source_row", "smiles"]].to_csv(p1_dir / "id_smiles_only.csv", index=False)
        df[df["split"] == "ood"][["source_row", "smiles"]].to_csv(p1_dir / "ood_smiles_only.csv", index=False)

    # Part 2: within-QM40 ZPVE ceiling subsets (fixed n >= 21 OOD set)
    if ridge_path.is_file() and all((FIXTURE_DIR / f"qm40ap_nmax{c}" / "fit_train_val.csv").is_file() for c in CEILINGS):
        return json.loads(ridge_path.read_text(encoding="utf-8"))

    print("Preparing Part 2 within-QM40 ZPVE ceiling fixtures & matching r=0 Ridge baselines...", flush=True)
    qm9_truth, qm40_truth = load_raw_truth_maps()
    df_ap = pd.read_csv(ROOT / "data" / "splits" / "qm9_zpve@qm40ap.csv", low_memory=False)
    df_ap["source_row"] = np.arange(len(df_ap), dtype=int)
    df_ap_true = fill_x5_truth(df_ap, "zpve", qm9_truth, qm40_truth)

    ood_sub = df_ap_true[df_ap_true["split"] == "ood"].reset_index(drop=True)
    id_sub = df_ap_true[df_ap_true["split"] == "id"].reset_index(drop=True)
    y_ood_true = ood_sub["y"].to_numpy(dtype=np.float64)
    y_id_true = id_sub["y"].to_numpy(dtype=np.float64)

    # Precompute env0 and stoichiometry on OOD and ID once
    ood_smiles = ood_sub["smiles"].tolist()
    id_smiles = id_sub["smiles"].tolist()
    ood_env0 = fragment_counts(ood_smiles, "env0")
    id_env0 = fragment_counts(id_smiles, "env0")
    from rdkit import Chem
    vocab = sorted({
        a.GetSymbol()
        for s in df_ap[df_ap["split"] == "train"]["smiles"].tolist()
        for a in Chem.MolFromSmiles(s).GetAtoms()
        if a.GetSymbol() != "H"
    })
    X_ood_elem = stoichiometry_matrix(ood_smiles, vocab)
    X_id_elem = stoichiometry_matrix(id_smiles, vocab)

    ceiling_ridges = {}
    for c in (*CEILINGS, 20):
        tr = df_ap[(df_ap["split"] == "train") & (df_ap["n_heavy"] <= c)].reset_index(drop=True)
        val = df_ap[(df_ap["split"] == "val") & (df_ap["n_heavy"] <= c)].reset_index(drop=True)
        if c in CEILINGS:
            cdir = FIXTURE_DIR / f"qm40ap_nmax{c}"
            cdir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({
                "smiles": tr["smiles"].tolist() + val["smiles"].tolist(),
                "y": np.concatenate([tr["y"].to_numpy(dtype=np.float64), val["y"].to_numpy(dtype=np.float64)]),
                "split": ["train"] * len(tr) + ["val"] * len(val),
            }).to_csv(cdir / "fit_train_val.csv", index=False)
            id_sub[["source_row", "smiles"]].to_csv(cdir / "id_smiles_only.csv", index=False)
            ood_sub[["source_row", "smiles"]].to_csv(cdir / "ood_smiles_only.csv", index=False)

        y_tr = tr["y"].to_numpy(dtype=np.float64)
        y_val = val["y"].to_numpy(dtype=np.float64)
        tr_smi = tr["smiles"].tolist()
        val_smi = val["smiles"].tolist()

        # Fit Morgan r=0 ridge (matching X3)
        vec = DictVectorizer(sparse=True)
        X_tr_e0 = vec.fit_transform(fragment_counts(tr_smi, "env0"))
        X_val_e0 = vec.transform(fragment_counts(val_smi, "env0"))
        best_a0, best_v0, best_m0 = None, float("inf"), None
        for a in ALPHAS:
            m = Ridge(alpha=a, solver="lsqr", tol=1e-4, fit_intercept=True).fit(X_tr_e0, y_tr)
            vr = rmse(y_val, m.predict(X_val_e0))
            if vr < best_v0:
                best_v0, best_a0, best_m0 = vr, a, m
        yp_e0_ood = best_m0.predict(vec.transform(ood_env0))
        yp_e0_id = best_m0.predict(vec.transform(id_env0))

        # Fit elem_H stoichiometry ridge
        X_tr_el = stoichiometry_matrix(tr_smi, vocab)
        X_val_el = stoichiometry_matrix(val_smi, vocab)
        best_ae, best_ve, best_me = None, float("inf"), None
        for a in ALPHAS:
            m = Ridge(alpha=a, solver="cholesky", fit_intercept=True).fit(X_tr_el, y_tr)
            vr = rmse(y_val, m.predict(X_val_el))
            if vr < best_ve:
                best_ve, best_ae, best_me = vr, a, m
        yp_el_ood = best_me.predict(X_ood_elem)
        yp_el_id = best_me.predict(X_id_elem)

        ceiling_ridges[f"nmax{c}"] = {
            "n_max": c,
            "n_train": len(tr),
            "n_val": len(val),
            "morgan_r0_ridge": {
                "alpha": best_a0,
                "id_rmse": rmse(y_id_true, yp_e0_id),
                "ood_rmse": rmse(y_ood_true, yp_e0_ood),
                "ood_slope": ols_slope(y_ood_true, yp_e0_ood),
            },
            "elem_H_ridge": {
                "alpha": best_ae,
                "id_rmse": rmse(y_id_true, yp_el_id),
                "ood_rmse": rmse(y_ood_true, yp_el_ood),
                "ood_slope": ols_slope(y_ood_true, yp_el_ood),
            },
        }
        print(
            f"  [nmax={c:2d} | n_tr={len(tr):5d}] morgan_r0 OOD={ceiling_ridges[f'nmax{c}']['morgan_r0_ridge']['ood_rmse']:.5f} | "
            f"elem_H OOD={ceiling_ridges[f'nmax{c}']['elem_H_ridge']['ood_rmse']:.5f}",
            flush=True,
        )

    ridge_path.write_text(json.dumps(ceiling_ridges, indent=2), encoding="utf-8")
    return ceiling_ridges


def run_single_job(part_tag: str, fixture_name: str, readout: str, seed: int, add_h: bool, gpu_id: int, epochs: int = 100, warmup: int = 2) -> dict:
    out_dir = RUN_ROOT / part_tag / readout / f"seed{seed}"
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

    fdir = FIXTURE_DIR / fixture_name
    cp_dir = out_dir / "chemprop"
    log_path = out_dir / "train.log"
    h_flag = ["--add-h"] if add_h else []

    t0 = time.time()
    started = utc()
    train_cmd = [
        PYTHON_BIN,
        str(ROOT / "scripts" / "chemprop_plug.py"),
        "train",
        "--data-path", str(fdir / "fit_train_val.csv"),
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
        *h_flag,
        *READOUT_FLAGS[readout],
    ]

    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(f"# CMD: {' '.join(train_cmd)}\n# GPU: {gpu_id} START: {started}\n\n")
        lf.flush()
        p_tr = subprocess.run(train_cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
        if p_tr.returncode != 0:
            raise RuntimeError(f"Train failed ({p_tr.returncode}) for {part_tag}/{readout}/seed{seed}; see {log_path}")

        best_ckpt = cp_dir / "model_0" / "best.pt"
        if not best_ckpt.is_file():
            raise RuntimeError(f"Missing best.pt for {part_tag}/{readout}/seed{seed}")

        for sp in ("id", "ood"):
            pred_csv = out_dir / f"{sp}_preds.csv"
            pred_cmd = [
                PYTHON_BIN,
                str(ROOT / "scripts" / "chemprop_plug.py"),
                "predict",
                "--test-path", str(fdir / f"{sp}_smiles_only.csv"),
                "--model-paths", str(best_ckpt),
                "--preds-path", str(pred_csv),
                "-s", "smiles",
                "--num-workers", "0",
                "--accelerator", "gpu",
                "--devices", "1",
                *h_flag,
            ]
            lf.write(f"\n# PREDICT {sp}: {' '.join(pred_cmd)}\n")
            lf.flush()
            p_pr = subprocess.run(pred_cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
            if p_pr.returncode != 0 or not pred_csv.is_file():
                raise RuntimeError(f"Predict {sp} failed for {part_tag}/{readout}/seed{seed}")

    meta = {
        "schema": "icml2027-expd2-zpve-v5",
        "part_tag": part_tag,
        "fixture": fixture_name,
        "readout": readout,
        "add_h": add_h,
        "seed": seed,
        "gpu": gpu_id,
        "epochs": epochs,
        "warmup_epochs": warmup,
        "started_utc": started,
        "finished_utc": utc(),
        "elapsed_sec": round(time.time() - t0, 1),
        "status": "complete",
    }
    mpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def summarize_results() -> dict:
    ridges = json.loads((FIXTURE_DIR / "ceiling_ridges.json").read_text(encoding="utf-8"))
    qm9_truth, qm40_truth = load_raw_truth_maps()
    df_qp = fill_x5_truth(pd.read_csv(ROOT / "data" / "splits" / "qm9_zpve@qm40qp.csv", low_memory=False), "zpve", qm9_truth, qm40_truth)
    df_ap = fill_x5_truth(pd.read_csv(ROOT / "data" / "splits" / "qm9_zpve@qm40ap.csv", low_memory=False), "zpve", qm9_truth, qm40_truth)

    y_qp_id = df_qp[df_qp["split"] == "id"]["y"].to_numpy(dtype=np.float64)
    y_qp_ood = df_qp[df_qp["split"] == "ood"]["y"].to_numpy(dtype=np.float64)
    y_ap_id = df_ap[df_ap["split"] == "id"]["y"].to_numpy(dtype=np.float64)
    y_ap_ood = df_ap[df_ap["split"] == "ood"]["y"].to_numpy(dtype=np.float64)

    def collect(part_tag: str, readouts: tuple, seeds: list[int], y_id: np.ndarray, y_ood: np.ndarray):
        res = {}
        for rd in readouts:
            id_v, ood_v, sl_v = [], [], []
            for s in seeds:
                pdir = RUN_ROOT / part_tag / rd / f"seed{s}"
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
                res[rd] = {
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
        return res

    out = {
        "schema": "icml2027-expd2-zpve-summary-v5",
        "generated_utc": utc(),
        "part1_qm9_to_qm40_explicit_h": collect("part1_qm40qp_addh", ("cp_sum", "cp_sumlinbn", "cp_addbn"), [0, 1, 2, 3, 4], y_qp_id, y_qp_ood),
        "part2_within_qm40_ceilings": {
            f"nmax{c}": {
                "ridges": ridges[f"nmax{c}"],
                "neural": collect(f"part2_qm40ap_nmax{c}", ("cp_sumlinbn", "cp_addbn"), [0, 1, 2], y_ap_id, y_ap_ood),
            }
            for c in CEILINGS
        },
        "part2_nmax20_ridges_ref": ridges["nmax20"],
    }

    print("\n=== Exp D2 ZPVE Decomposition Summary ===", flush=True)
    print("  [Part 1: QM9->QM40 ZPVE Explicit-H (--add-h)]")
    for rd, r in out["part1_qm9_to_qm40_explicit_h"].items():
        print(f"    {rd:12s} (n={r['n_seeds']}) | ID={r['id_rmse_mean']:.5f} | OOD={r['ood_rmse_mean']:.5f}±{r['ood_rmse_std']:.5f} | sl={r['ood_slope_mean']:.3f}")
    print("  [Part 2: Within-QM40 ZPVE Ceiling Progression (fixed n>=21 OOD)]")
    for c in CEILINGS:
        blk = out["part2_within_qm40_ceilings"][f"nmax{c}"]
        rm0 = blk["ridges"]["morgan_r0_ridge"]["ood_rmse"]
        parts = [f"r0_ridge={rm0:.5f}"]
        for rd, r in blk["neural"].items():
            parts.append(f"{rd}={r['ood_rmse_mean']:.5f}±{r['ood_rmse_std']:.5f}(n={r['n_seeds']})")
        print(f"    nmax={c:2d} | " + " | ".join(parts))

    out_p = ROOT / "results_table_inputs" / "zpve_decomp_expd2_v5.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_p}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--jobs-per-gpu", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    prepare_fixtures()
    if args.summarize_only:
        summarize_results()
        return

    if args.smoke:
        print("Exp D2 smoke: part2_qm40ap_nmax13 cp_sumlinbn add_h=True seed0 (2 epochs)...", flush=True)
        meta = run_single_job("part2_qm40ap_nmax13", "qm40ap_nmax13", "cp_sumlinbn", 0, add_h=True, gpu_id=0, epochs=2, warmup=1)
        print("  SMOKE OK:", json.dumps(meta), flush=True)
        shutil.rmtree(RUN_ROOT / "part2_qm40ap_nmax13" / "cp_sumlinbn" / "seed0")
        return

    gpus = [int(x) for x in args.gpus.split(",")]
    # Schedule fast Part 2 ceilings first (~25 min), then Part 1 --add-h on full QM9->QM40 (~2h)
    jobs = []
    for c in CEILINGS:
        for rd in ("cp_sumlinbn", "cp_addbn"):
            for s in (0, 1, 2):
                jobs.append((f"part2_qm40ap_nmax{c}", f"qm40ap_nmax{c}", rd, s, False))
    for rd in ("cp_sum", "cp_sumlinbn", "cp_addbn"):
        for s in (0, 1, 2, 3, 4):
            jobs.append(("part1_qm40qp_addh", "qm9_zpve@qm40qp", rd, s, True))

    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)
    lock = threading.Lock()
    ct = {"done": 0, "skipped": 0, "failed": 0, "total": len(jobs)}
    t0 = time.time()

    def worker(gpu_id: int, slot: int):
        while True:
            try:
                ptag, fname, rd, s, add_h = q.get_nowait()
            except queue.Empty:
                return
            mp = RUN_ROOT / ptag / rd / f"seed{s}" / "metrics.json"
            already = mp.is_file() and json.loads(mp.read_text()).get("status") == "complete"
            try:
                meta = run_single_job(ptag, fname, rd, s, add_h=add_h, gpu_id=gpu_id, epochs=100, warmup=2)
                with lock:
                    ct["skipped" if already else "done"] += 1
                    fin = ct["done"] + ct["skipped"]
                    print(f"[{utc()}] D2 GPU{gpu_id}.{slot} OK ({fin}/{ct['total']}, fail={ct['failed']}) {ptag} {rd} s{s} ({meta['elapsed_sec']}s)", flush=True)
            except Exception as e:
                with lock:
                    ct["failed"] += 1
                    print(f"[{utc()}] D2 GPU{gpu_id}.{slot} FAIL {ptag} {rd} s{s}: {e}", flush=True)
            finally:
                q.task_done()

    print(f"Launching {len(jobs)} Exp D2 jobs across GPUs {gpus} ({args.jobs_per_gpu}/GPU)...", flush=True)
    threads = [threading.Thread(target=worker, args=(g, sl), daemon=True) for g in gpus for sl in range(args.jobs_per_gpu)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    print(f"\nExp D2 finished in {(time.time() - t0)/60:.1f} min: {ct}", flush=True)
    summarize_results()


if __name__ == "__main__":
    main()
