"""Homologous-series test: train on chains of <=10 carbons, test on 11-30. Label = Crippen MR (linear in n).

    python scripts/analyze_alkane.py --runs runs_alk --out results_alk
"""
import argparse
import glob
import json
import os
import os.path as osp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs_alk")
ap.add_argument("--out", default="results_alk")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

order = ["dmpnn_mean", "dmpnn_mean_n", "dmpnn_sum", "gin_mean", "gin_sum", "gin_sum_w", "gin_add", "add_env1", "add_none", "ridge_env1"]
rows, preds = [], {}
for p in glob.glob(osp.join(args.runs, "alkane_mr", "*", "seed*", "metrics.json")):
    m = json.load(open(p))
    z = np.load(osp.join(osp.dirname(p), "preds.npz"))
    ood, tr = z["split"] == "ood", z["split"] == "train"
    n_c = np.array([len(s) - len(s.lstrip("C")) for s in z["smiles"]])  # leading carbons = chain length
    rows.append(dict(model=m["model"], seed=m["seed"], id_rmse=m["id"]["rmse"], ood_rmse=m["ood"]["rmse"],
                     slope=m["ood_compression"]["slope"],
                     ood_mean_pred=float(z["pred"][ood].mean()), ood_mean_true=float(z["y"][ood].mean()),
                     longest_pred=float(np.mean([z["pred"][i] for i in np.where(ood & (n_c == n_c[ood].max()))[0]])),
                     longest_true=float(np.mean([z["y"][i] for i in np.where(ood & (n_c == n_c[ood].max()))[0]]))))
    preds.setdefault(m["model"], []).append((z["smiles"], z["y"], z["pred"], z["split"], n_c))
d = pd.DataFrame(rows)
g = d.groupby("model").agg(id_rmse=("id_rmse", "mean"), ood_rmse=("ood_rmse", "mean"), ood_std=("ood_rmse", "std"),
                           slope=("slope", "mean"), longest_pred=("longest_pred", "mean"), longest_true=("longest_true", "mean"))
g = g.reindex([m for m in order if m in g.index])
g["ood_over_id"] = g.ood_rmse / g.id_rmse
g.round(4).to_csv(osp.join(args.out, "alkane_summary.csv"))
lines = ["# Homologous series (train: chain length <= 10, OOD: 11..30; label = Crippen MR, exactly additive)\n",
         "| model | ID RMSE | OOD RMSE | ± std | OOD/ID | slope | pred at longest chain | true |",
         "|---|---|---|---|---|---|---|---|"]
for m, r in g.iterrows():
    lines.append(f"| {m} | {r.id_rmse:.3g} | {r.ood_rmse:.3g} | {r.ood_std:.2g} | {r.ood_over_id:.1f} | {r.slope:.2f} | {r.longest_pred:.1f} | {r.longest_true:.1f} |")
open(osp.join(args.out, "alkane.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# figure: prediction vs chain length for plain n-alkanes (end group "") and the 1-ol
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, suffix, title in zip(axes, ["", "O"], ["n-alkanes C_nH_2n+2", "n-alkanols C_nH_2n+1OH"]):
    for model in [m for m in order if m in preds and m != "gin_sum_w"]:
        xs, ys = {}, {}
        for smiles, y, pr, sp, n_c in preds[model]:
            for s_, y_, p_, n_ in zip(smiles, y, pr, n_c):
                if s_ == "C" * n_ + suffix:
                    xs.setdefault(n_, []).append(p_); ys[n_] = y_
        ns = sorted(xs)
        ax.plot(ns, [np.mean(xs[n]) for n in ns], marker=".", ms=3, lw=1.2, label=model)
    ax.plot(ns, [ys[n] for n in ns], "k--", lw=1.5, label="truth")
    ax.axvline(10.5, color="0.6", lw=0.8)
    ax.set_title(title); ax.set_xlabel("chain length n (train <= 10)")
axes[0].set_ylabel("predicted MR"); axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(osp.join(args.out, "fig_alkane.png"), dpi=150)
