"""Evaluate PREREGISTRATION_size.md: label-extrapolation vs size-extrapolation.

    python scripts/analyze_size.py --roots runs runs_size --out results_size
"""
import argparse
import glob
import json
import os
import os.path as osp
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from addood.data import SIZE_TASKS, load_task, n_heavy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--roots", nargs="+", default=["runs", "runs_size"])
ap.add_argument("--out", default="results_size")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

rows = []
for root in args.roots:
    for p in glob.glob(osp.join(root, "*", "*", "seed*", "metrics.json")):
        m = json.load(open(p))
        rows.append(dict(task=m["task"], model=m["model"], seed=m["seed"], ood=m["ood"]["rmse"], id=m["id"]["rmse"]))
d = pd.DataFrame(rows).drop_duplicates(["task", "model", "seed"], keep="last")
mean_of = lambda t, m: d[(d.task == t) & (d.model == m)].ood.mean()
MODELS = ["dmpnn_mean", "dmpnn_mean_n", "dmpnn_sum", "add_env1", "add_none"]

L = ["# 尺寸匹配的标签 OOD：结果（判定规则见 PREREGISTRATION_size.md）\n"]
# split diagnostics
L.append("## 划分诊断\n")
L.append("| 划分 | 训练平均尺寸 | OOD 平均尺寸 | OOD 尺寸超出训练范围 | OOD 标签超出训练范围 | corr(标签, 尺寸) |")
L.append("|---|---|---|---|---|---|")
diag = {}
for base in SIZE_TASKS:
    for kind in ("orig", "sizematch", "sizeood"):
        t = base if kind == "orig" else f"{base}@{kind}"
        df = load_task(t)
        n, y, sp = n_heavy(df.smiles), df.y.to_numpy(float), df.split.to_numpy()
        tr, o = sp == "train", sp == "ood"
        lab_out = float(((y[o] < y[tr].min()) | (y[o] > y[tr].max())).mean())
        diag[t] = lab_out
        L.append(f"| {t} | {n[tr].mean():.1f} | {n[o].mean():.1f} | {100 * ((n[o] < n[tr].min()) | (n[o] > n[tr].max())).mean():.1f}% | "
                 f"{100 * lab_out:.1f}% | {stats.spearmanr(y, n).statistic:.2f} |")

L.append("\n## OOD RMSE（3 个种子均值 ± 标准差）\n")
L.append("| 任务 | 划分 | " + " | ".join(MODELS) + " |")
L.append("|---|---|" + "---|" * len(MODELS))
for base in SIZE_TASKS:
    for kind in ("orig", "sizematch", "sizeood"):
        t = base if kind == "orig" else f"{base}@{kind}"
        cells = []
        for m in MODELS:
            x = d[(d.task == t) & (d.model == m)].ood
            cells.append(f"{x.mean():.4g} ± {x.std():.2g} ({len(x)})" if len(x) else "–")
        L.append(f"| {base} | {kind} | " + " | ".join(cells) + " |")

L.append("\n## 预注册指标\n")
L.append("G = (mean−sum)/mean；R = (mean−mean_n)/(mean−sum)；A = (sum−add_env1)/sum；A_none = (sum−add_none)/sum\n")
L.append("| 任务 | 划分 | G | R | A (add_env1) | A (add_none) | 标签超范围 |")
L.append("|---|---|---|---|---|---|---|")
G = {}
for base in SIZE_TASKS:
    for kind in ("orig", "sizematch", "sizeood"):
        t = base if kind == "orig" else f"{base}@{kind}"
        mn, mnn, sm, a, an = (mean_of(t, m) for m in MODELS)
        g = (mn - sm) / mn
        r = (mn - mnn) / (mn - sm) if mn > sm else float("nan")
        G[(base, kind)] = g
        L.append(f"| {base} | {kind} | {g:+.2f} | {r:.2f} | {(sm - a) / sm:+.2f} | {(sm - an) / sm:+.2f} | {100 * diag[t]:.0f}% |")

L.append("\n## 判定（逐任务；规则：G(orig)≥0.2 才判；sizematch 仅在标签超范围比例 ≥20% 时参与）\n")
L.append("| 任务 | G(orig) | G(sizematch) | G(sizeood) | 标签超范围(sizematch) | 判定 |")
L.append("|---|---|---|---|---|---|")
for base in SIZE_TASKS:
    go, gm, gs = G[(base, "orig")], G[(base, "sizematch")], G[(base, "sizeood")]
    lab = diag[f"{base}@sizematch"]
    if go < 0.2:
        v = "mean 没有失败，不判定"
    elif lab < 0.20:
        v = "sizematch 未检验标签外推，不判定"
    elif gm >= 0.5 * go:
        v = "支持 H2（失败与尺寸无关，与原子计数有关）"
    else:
        v = "支持 H1（失败主要由尺寸造成）"
    L.append(f"| {base} | {go:+.2f} | {gm:+.2f} | {gs:+.2f} | {100 * lab:.0f}% | {v} |")

L.append("\n## 配对检验（sum 对 mean，以及 add_env1 对 sum；按种子配对，仅描述）\n")
L.append("| 任务 | 划分 | 比较 | 平均改善 | 胜出种子 | p |")
L.append("|---|---|---|---|---|---|")
for base in SIZE_TASKS:
    for kind in ("orig", "sizematch", "sizeood"):
        t = base if kind == "orig" else f"{base}@{kind}"
        for b, a, name in (("dmpnn_mean", "dmpnn_sum", "sum vs mean"), ("dmpnn_sum", "add_env1", "add_env1 vs sum")):
            x = d[(d.task == t) & (d.model == b)].set_index("seed").ood
            y2 = d[(d.task == t) & (d.model == a)].set_index("seed").ood
            s = x.index.intersection(y2.index)
            if len(s) < 2:
                continue
            gain = (x[s] - y2[s]) / x[s]
            L.append(f"| {base} | {kind} | {name} | {100 * gain.mean():+.1f}% | {int((gain > 0).sum())}/{len(s)} | {stats.ttest_rel(x[s], y2[s]).pvalue:.3g} |")
open(osp.join(args.out, "size.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
