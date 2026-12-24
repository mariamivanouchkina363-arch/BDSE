"""Preregistered analysis for PREREGISTRATION_abc.md (E-A, E-B, E-C). Written before any run; do not edit after the
first run (its SHA-256 is recorded in the preregistration).

    python scripts/analyze_abc.py status            # counts finished runs only, prints no metric
    python scripts/analyze_abc.py ea|eb|ec [--root .]   # verdict + tables -> results_abc/<exp>.md, <exp>.json
"""
import argparse
import glob
import json
import os
import os.path as osp
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
SEEDS = [0, 1, 2]
EA_TASKS = ["qm9_alpha@boom", "qm9_cv@boom", "qm9_zpve@boom"]
EA_READOUTS = ["mean", "sumbnlin", "atomsum", "atomsumbnlin"]
EC_BASE = ["qm9_alpha", "qm9_cv", "qm9_zpve"]
EC_SPLITS = ["orig", "sizematch", "sizeood"]
EC_MODELS = ["dmpnn_mean", "dmpnn_mean_n", "dmpnn_mean_nh", "dmpnn_mean_ce", "dmpnn_mean_c", "dmpnn_sum"]
EB_MODELS = ["dmpnn_mean", "dmpnn_mean_n", "dmpnn_mean_c", "dmpnn_sum", "dmpnn_sumlin"]
LAMBDAS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
FAMILIES = ["int", "bnd"]
SPLITS_B = ["tail", "sizeood"]


def ec_task(base, split):
    return base if split == "orig" else f"{base}@{split}"


def eb_task(fam, lam, split):
    return f"syn_add@{split}" if lam == 0 else f"syn_{fam}{lam:g}@{split}"


def eb_tasks():
    out = []
    for split in SPLITS_B:
        out.append(eb_task(None, 0.0, split))
        out += [eb_task(f, l, split) for f in FAMILIES for l in LAMBDAS[1:]]
    return out


# ----------------------------------------------------------------------------- loading

def gnn_metric(root, task, model, seed, split="ood"):
    p = osp.join(root, "runs_abc", task, model, f"seed{seed}", "metrics.json")
    if not osp.exists(p):
        return None
    m = json.load(open(p))
    return m[split]["rmse"] if split in m else m.get(split, {}).get("rmse")


def gnn_r2(root, task, model, seed=0, split="id"):
    p = osp.join(root, "runs_abc", task, model, f"seed{seed}", "metrics.json")
    return None if not osp.exists(p) else json.load(open(p))[split]["r2"]


def mbert_rmse(root, task, readout, seed, split="ood"):
    d = osp.join(root, "runs_abc_ea", task, readout, f"seed{seed}")
    p = osp.join(d, f"{split}_preds.csv")
    if not osp.exists(osp.join(d, "run.json")) or not osp.exists(p):
        return None
    truth = pd.read_csv(osp.join(root, "data", "splits", f"{task}.csv"))
    truth = truth[truth.split == split]
    pred = pd.read_csv(p)
    assert len(pred) == len(truth) and (pred.smiles.to_numpy() == truth.smiles.to_numpy()).all(), (task, readout, seed)
    return float(np.sqrt(np.mean((pred.y.to_numpy() - truth.y.to_numpy()) ** 2)))


def seeds_of(fn, *a):
    v = [fn(*a, s) for s in SEEDS]
    return None if any(x is None for x in v) else np.array(v)


# ----------------------------------------------------------------------------- E-A

def analyze_ea(root):
    rows, verdict = [], {}
    a1 = a2 = a3 = 0
    a1_neg = 0
    for t in EA_TASKS:
        v = {r: seeds_of(lambda tt, rr, s: mbert_rmse(root, tt, rr, s), t, r) for r in EA_READOUTS}
        if any(x is None for x in v.values()):
            raise SystemExit(f"E-A incomplete: {t}")
        mu = {r: float(v[r].mean()) for r in EA_READOUTS}
        B = mu["mean"]
        i1 = (mu["sumbnlin"] - mu["atomsumbnlin"]) / mu["sumbnlin"]
        i3 = (mu["atomsum"] - mu["atomsumbnlin"]) / mu["atomsum"]
        ratio = mu["atomsumbnlin"] / B
        seeds_below = int((v["atomsumbnlin"] < B).sum())
        a1 += i1 >= 0.10
        a1_neg += i1 <= 0
        a2 += (ratio <= 0.5) and seeds_below == 3
        a3 += i3 >= 0.10
        rows.append(dict(task=t, **{r: mu[r] for r in EA_READOUTS}, I_atom_vs_token=i1, I_lin_vs_mlp_atom=i3,
                         atomsumbnlin_over_B=ratio, seeds_below_B=seeds_below))
    verdict["H_A1"] = "supported" if a1 >= 2 else ("not supported" if a1_neg >= 2 else "inconclusive")
    verdict["H_A2"] = "pass" if a2 >= 2 else "fail"
    verdict["H_A3"] = "supported" if a3 >= 2 else "not supported"
    verdict["counts"] = dict(A1=int(a1), A1_neg=int(a1_neg), A2=int(a2), A3=int(a3))
    return rows, verdict


# ----------------------------------------------------------------------------- E-C

def analyze_ec(root):
    rows, verdict = [], {"tasks": {}}
    for base in EC_BASE:
        for split in EC_SPLITS:
            t = ec_task(base, split)
            v = {m: seeds_of(lambda tt, mm, s: gnn_metric(root, tt, mm, s), t, m) for m in EC_MODELS}
            if any(x is None for x in v.values()):
                raise SystemExit(f"E-C incomplete: {t}")
            mu = {m: float(v[m].mean()) for m in EC_MODELS}
            mean, sm = mu["dmpnn_mean"], mu["dmpnn_sum"]
            G = (mean - sm) / mean
            R = {k: (mean - mu[f"dmpnn_mean_{k}"]) / (mean - sm) for k in ("n", "nh", "ce", "c")}
            rows.append(dict(task=t, **{m.replace("dmpnn_", ""): mu[m] for m in EC_MODELS}, G=G,
                             **{f"R_{k}": R[k] for k in R}))
    by = {r["task"]: r for r in rows}
    h_explains = per_elem = 0
    judged = 0
    for base in ("qm9_alpha", "qm9_cv"):  # preregistered tasks, as in P1
        r = by[f"{base}@sizematch"]
        if r["G"] < 0.2:
            verdict["tasks"][base] = "not judged (G < 0.2)"
            continue
        judged += 1
        if r["R_c"] - r["R_nh"] >= 0.25:
            per_elem += 1
            verdict["tasks"][base] = "per-element beyond H"
        elif r["R_nh"] >= r["R_c"] - 0.10:
            h_explains += 1
            verdict["tasks"][base] = "H count explains"
        else:
            verdict["tasks"][base] = "intermediate"
        verdict["tasks"][base + "_P1_replicates"] = bool(r["R_c"] >= 0.5 and r["R_c"] - r["R_n"] >= 0.25)
    if judged == 2 and per_elem == 2:
        verdict["H_C"] = "per-element counts beyond the H count"
    elif judged == 2 and h_explains == 2:
        verdict["H_C"] = "heavy-atom and H counts explain the effect"
    else:
        verdict["H_C"] = "intermediate / mixed"
    return rows, verdict


# ----------------------------------------------------------------------------- E-B

def auc(score, label):
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def analyze_eb(root):
    rows = []
    for t in eb_tasks():
        v = {m: seeds_of(lambda tt, mm, s: gnn_metric(root, tt, mm, s), t, m) for m in EB_MODELS}
        r2 = gnn_r2(root, t, "ridge_env1")
        if any(x is None for x in v.values()) or r2 is None:
            raise SystemExit(f"E-B incomplete: {t}")
        mu = {m: float(v[m].mean()) for m in EB_MODELS}
        mean, sm = mu["dmpnn_mean"], mu["dmpnn_sum"]
        rows.append(dict(task=t, **{m.replace("dmpnn_", ""): mu[m] for m in EB_MODELS}, D=1 - r2,
                         A_lin=(sm - mu["dmpnn_sumlin"]) / sm,
                         R_n=(mean - mu["dmpnn_mean_n"]) / (mean - sm), R_c=(mean - mu["dmpnn_mean_c"]) / (mean - sm)))
    by = {r["task"]: r for r in rows}
    verdict = {"cells": {}}
    b1 = 0
    for fam in FAMILIES:
        for split in SPLITS_B:
            a = [by[eb_task(fam, l, split)]["A_lin"] for l in LAMBDAS]
            rho = float(spearmanr(LAMBDAS, a).correlation)
            verdict["cells"][f"{fam}@{split}"] = rho
            b1 += rho <= -0.8
    ctrl = all(by[eb_task(None, 0.0, s)]["A_lin"] >= 0.2 for s in SPLITS_B)
    verdict["H_B1"] = "supported" if (b1 >= 3 and ctrl) else "not supported"
    verdict["H_B1_detail"] = dict(cells_rho_le_m08=int(b1), positive_control_lambda0=bool(ctrl))
    D = np.array([r["D"] for r in rows])
    A = np.array([r["A_lin"] for r in rows])
    rho = float(spearmanr(-D, A).correlation)
    au = auc(-D, A >= 0.2)
    verdict["H_B2"] = "supported" if (rho >= 0.5 and au is not None and au >= 0.8) else "not supported"
    verdict["H_B2_detail"] = dict(n=len(rows), spearman_negD_A=rho, auc_A_ge_02=au)
    r = by["syn_add@sizeood"]
    verdict["H_B3"] = "supported" if r["R_c"] - r["R_n"] >= 0.25 else "not supported"
    verdict["H_B3_detail"] = dict(R_n=r["R_n"], R_c=r["R_c"])
    return rows, verdict


# ----------------------------------------------------------------------------- status / main

def status(root):
    n = lambda pat: len(glob.glob(osp.join(root, pat)))
    ea = n("runs_abc_ea/*/*/seed*/run.json")
    gnn = n("runs_abc/*/*/seed*/metrics.json")
    syn = n("runs_abc/syn_*/*/seed*/metrics.json")
    print(f"E-A ModernBERT {ea}/{len(EA_TASKS) * len(EA_READOUTS) * len(SEEDS)}")
    print(f"E-B synthetic {syn}/{len(eb_tasks()) * (len(EB_MODELS) * len(SEEDS) + 1)}")
    print(f"E-C D-MPNN {gnn - syn}/{len(EC_BASE) * len(EC_SPLITS) * len(EC_MODELS) * len(SEEDS)}")


def write(exp, rows, verdict, root):
    out = osp.join(root, "results_abc")
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(osp.join(out, f"{exp}_tasks.csv"), index=False)
    json.dump(verdict, open(osp.join(out, f"{exp}.json"), "w"), indent=1)
    with open(osp.join(out, f"{exp}.md"), "w") as f:
        f.write(f"# {exp.upper()} (PREREGISTRATION_abc.md)\n\n")
        f.write("Means over seeds 0-2 of OOD RMSE.\n\n")
        fmt = lambda x: f"{x:.4g}" if isinstance(x, (float, np.floating)) else str(x)
        f.write("| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n")
        for _, r in df.iterrows():
            f.write("| " + " | ".join(fmt(x) for x in r) + " |\n")
        f.write("\n\n## Verdict\n\n```json\n" + json.dumps(verdict, indent=1) + "\n```\n")
    print(json.dumps(verdict, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["status", "ea", "eb", "ec"])
    ap.add_argument("--root", default=ROOT)
    a = ap.parse_args()
    if a.what == "status":
        return status(a.root)
    rows, verdict = {"ea": analyze_ea, "eb": analyze_eb, "ec": analyze_ec}[a.what](a.root)
    write(a.what, rows, verdict, a.root)


if __name__ == "__main__":
    sys.exit(main())
