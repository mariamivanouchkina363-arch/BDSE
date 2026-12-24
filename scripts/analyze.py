"""Aggregate runs/ into tables and the paper's diagnostic figures.

    python scripts/analyze.py --runs runs --out results [--tasks ...] [--models ...]

Outputs
  summary.csv / summary.md      mean +- std over seeds of ID/OOD RMSE, OOD/ID ratio, compression slope, reach
  fig_parity_<task>.png         parity plots with the training label range shaded
  fig_hist_<task>.png           OOD label distribution vs. predicted distributions (compression)
  fig_coverage_<task>.png       OOD |error| vs. train-set fragment coverage (BRICS and env1)
"""
import argparse
import glob
import json
import os
import os.path as osp
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from addood.fragments import build_vocab, coverage, fragment_counts  # noqa: E402


def collect(runs):
    rows = []
    for path in glob.glob(osp.join(runs, "*", "*", "seed*", "metrics.json")):
        with open(path) as f:
            m = json.load(f)
        c = m.get("ood_compression", {})
        rows.append({
            "task": m["task"], "model": m["model"], "seed": m["seed"],
            "id_rmse": m.get("id", {}).get("rmse"), "ood_rmse": m.get("ood", {}).get("rmse"),
            "ood_mae": m.get("ood", {}).get("mae"), "ood_r2": m.get("ood", {}).get("r2"),
            "slope": c.get("slope"), "high_reach": c.get("high_reach"), "low_reach": c.get("low_reach"),
            "high_beyond": c.get("high_frac_beyond"), "low_beyond": c.get("low_frac_beyond"),
            "seconds": m.get("seconds"), "dir": osp.dirname(path),
        })
    df = pd.DataFrame(rows)
    if len(df):
        df["ood_id_ratio"] = df.ood_rmse / df.id_rmse
    return df


def _md(piv):
    head = "| " + " | ".join([piv.index.name or ""] + [str(c) for c in piv.columns]) + " |"
    rows = [head, "|---" * (len(piv.columns) + 1) + "|"]
    for i, r in piv.iterrows():
        rows.append("| " + " | ".join([str(i)] + ["–" if pd.isna(v) else f"{v:.3f}" for v in r]) + " |")
    return "\n".join(rows)


def summarize(df, out):
    cols = ["id_rmse", "ood_rmse", "ood_id_ratio", "slope", "high_reach", "low_reach", "high_beyond"]
    agg = df.groupby(["task", "model"])[cols].agg(["mean", "std", "count"])
    agg.to_csv(osp.join(out, "summary.csv"))
    lines = ["# OOD RMSE (mean ± std over seeds); best per task in bold\n"]
    piv_m = df.pivot_table(index="model", columns="task", values="ood_rmse", aggfunc="mean")
    piv_s = df.pivot_table(index="model", columns="task", values="ood_rmse", aggfunc="std",
                           dropna=False).reindex_like(piv_m)
    tasks = list(piv_m.columns)
    lines.append("| model | " + " | ".join(tasks) + " |")
    lines.append("|---" * (len(tasks) + 1) + "|")
    for model in piv_m.index:
        cells = []
        for t in tasks:
            v, s = piv_m.loc[model, t], piv_s.loc[model, t]
            if np.isnan(v):
                cells.append("–")
                continue
            txt = f"{v:.4g}" + (f" ± {s:.2g}" if not np.isnan(s) else "")
            cells.append(f"**{txt}**" if v == piv_m[t].min() else txt)
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    lines.append("\n# OOD compression slope (1 = no compression)\n")
    lines.append(_md(df.pivot_table(index="model", columns="task", values="slope", aggfunc="mean")))
    lines.append("\n# High-tail reach (0 = clipped at train max, 1 = perfect extrapolation)\n")
    lines.append(_md(df.pivot_table(index="model", columns="task", values="high_reach", aggfunc="mean")))
    with open(osp.join(out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def _load_preds(d):
    z = np.load(osp.join(d, "preds.npz"), allow_pickle=False)
    return {k: z[k] for k in z.files}


def _reference(runs_by_model):
    """Prediction file covering the most molecules (internal runs include train/val rows)."""
    preds = {m: _load_preds(d) for m, d in runs_by_model.items()}
    ref = max(preds.values(), key=lambda p: len(p["y"]))
    return preds, ref


def fig_parity(task, preds, ref, out):
    models = sorted(preds)
    n = len(models)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    tr = ref["split"] == "train"
    lo, hi = ref["y"][tr].min(), ref["y"][tr].max()
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.4 * rows), squeeze=False)
    for ax, model in zip(axes.flat, models):
        p = preds[model]
        y, pr, sp = p["y"], p["pred"], p["split"]
        ax.axhspan(lo, hi, color="0.9", zorder=0)
        ax.axvspan(lo, hi, color="0.9", zorder=0)
        for s, c, z in (("id", "0.45", 1), ("ood", "tab:red", 2)):
            m = sp == s
            ax.scatter(y[m], pr[m], s=3, alpha=0.5, c=c, zorder=z, label=s.upper(), rasterized=True)
        allv = np.concatenate([y, pr])
        a, b = np.percentile(allv, 0.1), np.percentile(allv, 99.9)
        ax.plot([a, b], [a, b], "k--", lw=0.8)
        ax.set_xlim(a, b), ax.set_ylim(a, b)
        ood = sp == "ood"
        ax.set_title(f"{model}\nOOD RMSE {np.sqrt(np.mean((pr[ood] - y[ood]) ** 2)):.3g}", fontsize=9)
        ax.set_xlabel("true"), ax.set_ylabel("pred")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, markerscale=3)
    fig.suptitle(f"{task}  (grey band = training label range)")
    fig.tight_layout()
    fig.savefig(osp.join(out, f"fig_parity_{task}.png"), dpi=150)
    plt.close(fig)


def fig_hist(task, preds, ref, out):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    y, sp = ref["y"], ref["split"]
    bins = np.linspace(y.min(), y.max(), 80)
    ax.hist(y[sp == "train"], bins=bins, density=True, color="0.8", label="train labels")
    ax.hist(y[sp == "ood"], bins=bins, density=True, histtype="step", color="k", lw=2, label="OOD labels")
    for model in sorted(preds):
        p = preds[model]
        ax.hist(p["pred"][p["split"] == "ood"], bins=bins, density=True, histtype="step", lw=1.2, label=f"pred: {model}")
    ax.set_title(f"{task}: OOD predictions vs. labels")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(osp.join(out, f"fig_hist_{task}.png"), dpi=150)
    plt.close(fig)


def task_coverage(task, smiles, split, out):
    path = osp.join(out, f"coverage_{task}.csv")
    if osp.exists(path):
        cov = pd.read_csv(path)
        if len(cov) == len(smiles):
            return cov
    cov = {"smiles": smiles}
    tr = split == "train"
    for scheme in ("brics", "env1", "env2"):
        counts = fragment_counts(smiles, scheme)
        vocab = build_vocab([c for c, t in zip(counts, tr) if t])
        cov[scheme] = coverage(counts, vocab)
    cov = pd.DataFrame(cov)
    cov.to_csv(path, index=False)
    return cov


def fig_coverage(task, preds, ref, out):
    if not (ref["split"] == "train").any():
        print(f"{task}: no run with train rows, skipping coverage")
        return
    cov = task_coverage(task, ref["smiles"].tolist(), ref["split"], out).set_index("smiles")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, scheme in zip(axes, ("brics", "env1")):
        ood_c = cov[scheme].to_numpy()[ref["split"] == "ood"]
        edges = np.unique(np.quantile(ood_c, np.linspace(0, 1, 7)))
        if len(edges) < 2:
            edges = np.array([ood_c.min(), ood_c.max() + 1e-9])
        centers = 0.5 * (edges[:-1] + edges[1:])
        for model in sorted(preds):
            p = preds[model]
            ood = p["split"] == "ood"
            c = cov[scheme].reindex(p["smiles"][ood]).to_numpy()
            err = np.abs(p["pred"] - p["y"])[ood]
            b = np.clip(np.digitize(c, edges[1:-1]), 0, len(centers) - 1)
            ax.plot(centers, [err[b == i].mean() if (b == i).any() else np.nan for i in range(len(centers))],
                    "o-", ms=3, label=model)
        ax.set_xlabel(f"train fragment coverage ({scheme})")
        ax.set_ylabel("OOD |error|")
        ax.set_title(f"{task}: {100 * np.mean(ood_c == 1):.0f}% of OOD fully covered", fontsize=9)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(osp.join(out, f"fig_coverage_{task}.png"), dpi=150)
    plt.close(fig)


def combo_report(df, out):
    """For fragment-combination holdout tasks: OOD RMSE split by whether every radius-1
    environment of the molecule was seen in training (env1 coverage == 1)."""
    rows = []
    for task, g in df[df.task.str.contains("@combo")].groupby("task"):
        seed0 = g.sort_values("seed").groupby("model").first()["dir"].to_dict()
        _, ref = _reference(seed0)
        cov = task_coverage(task, ref["smiles"].tolist(), ref["split"], out).set_index("smiles")
        for (model, seed), r in g.set_index(["model", "seed"]).iterrows():
            p = _load_preds(r["dir"])
            ood = p["split"] == "ood"
            c = cov["env1"].reindex(p["smiles"][ood]).to_numpy()
            err = (p["pred"] - p["y"])[ood]
            full = c >= 1 - 1e-9
            rmse = lambda m: float(np.sqrt(np.mean(err[m] ** 2))) if m.any() else float("nan")
            idm = p["split"] == "id"
            id_rmse = float(np.sqrt(np.mean((p["pred"][idm] - p["y"][idm]) ** 2))) if idm.any() else float("nan")
            rows.append(dict(task=task, model=model, seed=seed, id_rmse=id_rmse, ood_rmse=rmse(np.ones_like(full)),
                             covered_rmse=rmse(full), uncovered_rmse=rmse(~full),
                             n_covered=int(full.sum()), n_uncovered=int((~full).sum())))
    if not rows:
        return
    t = pd.DataFrame(rows)
    t.to_csv(osp.join(out, "combo_all.csv"), index=False)
    agg = t.groupby(["task", "model"]).agg(
        id_rmse=("id_rmse", "mean"), ood_rmse=("ood_rmse", "mean"), ood_std=("ood_rmse", "std"),
        covered_rmse=("covered_rmse", "mean"), uncovered_rmse=("uncovered_rmse", "mean"),
        n_covered=("n_covered", "first"), n_uncovered=("n_uncovered", "first")).reset_index()
    agg.to_csv(osp.join(out, "combo_summary.csv"), index=False)
    agg["gap"] = agg.ood_rmse / agg.id_rmse
    agg.to_csv(osp.join(out, "combo_summary.csv"), index=False)
    lines = ["# Fragment-combination holdout (OOD = unseen radius-2 environments)\n",
             "covered = OOD molecules whose radius-1 environments were all seen in training; "
             "gap = OOD/ID RMSE (the locality claim predicts a smaller gap, not just a smaller OOD RMSE)\n"]
    for task, g in agg.groupby("task"):
        lines.append(f"\n## {task}  (covered n={g.n_covered.iloc[0]}, uncovered n={g.n_uncovered.iloc[0]})\n")
        lines.append("| model | ID RMSE | OOD RMSE | ± std | gap OOD/ID | covered RMSE | uncovered RMSE |")
        lines.append("|---|---|---|---|---|---|---|")
        for _, r in g.sort_values("ood_rmse").iterrows():
            lines.append(f"| {r.model} | {r.id_rmse:.4g} | {r.ood_rmse:.4g} | {r.ood_std:.2g} | {r.gap:.3f} | "
                         f"{r.covered_rmse:.4g} | {r.uncovered_rmse:.4g} |")
    with open(osp.join(out, "combo.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--no-coverage", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df = collect(args.runs)
    if df.empty:
        sys.exit(f"no runs under {args.runs}")
    if args.tasks:
        df = df[df.task.isin(args.tasks)]
    if args.models:
        df = df[df.model.isin(args.models)]
    df.to_csv(osp.join(args.out, "all_runs.csv"), index=False)
    summarize(df, args.out)
    if not args.no_coverage:
        combo_report(df, args.out)
    for task, g in df.groupby("task"):
        seed0 = g.sort_values("seed").groupby("model").first()["dir"].to_dict()
        preds, ref = _reference(seed0)
        fig_parity(task, preds, ref, args.out)
        fig_hist(task, preds, ref, args.out)
        if not args.no_coverage:
            fig_coverage(task, preds, ref, args.out)
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
