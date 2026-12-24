#!/usr/bin/env python3
"""Deterministic publication-figure generator for ICML 2027 v6 (Branch A: Proposal 1+2 Fusion).

Generates vector PDFs + 300-DPI PNGs under icml/figures/:
  - fig1_v6_overview        (Main Fig 1: Branch A schematic + real QM9->QM40 alpha scatter incl. sum_linear & bias_free_sum_mlp)
  - fig2_v6_mechanism       (Main Fig 2: 3-panel mechanism — ReLU shutdown/wake-up, Z1 skeleton decay, Z2 intercept share)
  - fig3_v6_surgery_pareto  (Main Fig 3: ID vs OOD Pareto frontier — bias_free_sum_mlp & gated zero-retrain surgery)
  - fig4_v6_homog_scaling   (Main Fig 4: QM9->QM40 22-bin OOD RMSE scaling trajectories across full homogeneity family)

Usage (from the repository root where runs_icml/ or figure caches live):
  python scripts/make_icml_v6_figures.py --figs 1,2,3,4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "icml" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR = ROOT / "results_table_inputs"
RUNS_DIR = ROOT / "runs_icml"
CACHE_JSON = RES_DIR / "v6_fig_cache.json"
CACHE4_JSON = RES_DIR / "v6_fig4_cache.json"

# User-specified 6-color Mint-Teal x Coral-Pink palette
C1_MINT = "#82D8CE"       # Card 1: Soft Mint / Teal (RGB 130, 216, 206)
C2_LIGHTMINT = "#D6F0ED"  # Card 2: Light Mint (RGB 214, 240, 237)
C3_MISTMINT = "#EAF9F6"   # Card 3: Mist Mint (RGB 234, 249, 246)
C4_LIGHTPINK = "#FFECEB"  # Card 4: Light Pink (RGB 255, 236, 235)
C5_SOFTPINK = "#FDC7C7"   # Card 5: Soft Pink (RGB 253, 199, 199)
C6_CORAL = "#FD9C99"      # Card 6: Coral Pink (RGB 253, 156, 153)

# Same-hue deeper ink shades strictly derived from Card 1 (#82D8CE) and Card 6 (#FD9C99)
# for crisp legibility of thin curves, outlines, and small text on white paper
C_MINT_MID = "#3EB1A5"    # Medium teal-mint (strokes, sum-BN-linear edge, rad_gated, y/n+mean)
C_MINT_DEEP = "#1F7A70"   # Deep teal-mint (hero bias_free_sum_mlp, size_gated)
C_MINT_DARK = "#12524B"   # Darkest teal-mint (Delta+sum-BN-lin, high-contrast mint text)

C_CORAL_MID = "#E26D69"   # Crisp coral-red (sum-MLP curve & bar borders)
C_CORAL_DEEP = "#B44744"  # Deep coral-rose (coral bold text, sum+BN / free-bias distinction)
C_CORAL_DARK = "#7D2C2A"  # Darkest rose-ink (GINE Mode 2 dotted line, dark coral text)

C_SLATE = "#6D7B7A"       # Harmonized cool-neutral slate (ideal line, Env. ridge reference)
C_DARK = "#223332"        # Harmonized dark charcoal-teal ink (titles & axis labels)


def apply_icml_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "font.size": 7.4,
        "axes.titlesize": 7.6,
        "axes.labelsize": 7.2,
        "axes.edgecolor": "#5A6C6A",
        "axes.labelcolor": C_DARK,
        "xtick.color": "#384A48",
        "ytick.color": "#384A48",
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "legend.fontsize": 5.9,
        "legend.frameon": False,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E7F1F0",
        "grid.linewidth": 0.48,
        "lines.linewidth": 1.45,
        "lines.markersize": 3.8,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


def build_or_load_cache() -> dict:
    """Compute binned QM9->QM40 alpha statistics for sum_linear & bias_free_sum_mlp from run CSVs."""
    if CACHE_JSON.is_file():
        return json.loads(CACHE_JSON.read_text(encoding="utf-8"))

    # Load QM40 alpha true labels and heavy-atom counts
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_delta_learning_expa1 import fill_x5_truth, load_raw_truth_maps  # type: ignore

    qm9_t, qm40_t = load_raw_truth_maps()
    df = pd.read_csv(ROOT / "data" / "splits" / "qm9_alpha@qm40qp.csv", low_memory=False)
    df = fill_x5_truth(df, "alpha", qm9_t, qm40_t)
    ood = df[df["split"] == "ood"].reset_index(drop=True)
    y_true = ood["y"].to_numpy(dtype=np.float64)
    n_heavy = ood["n_heavy"].to_numpy(dtype=int)

    def load_5seed_mean(base_dir: Path) -> np.ndarray:
        preds = []
        for s in range(5):
            p = base_dir / f"seed{s}" / "ood_preds.csv"
            preds.append(pd.read_csv(p)["y"].to_numpy(dtype=np.float64))
        return np.mean(np.stack(preds, axis=0), axis=0)

    yp_bf = load_5seed_mean(RUNS_DIR / "ExpV6_biasfree_cp" / "qm9_alpha@qm40qp" / "bias_free_sum_mlp")
    yp_fl = load_5seed_mean(RUNS_DIR / "ExpC2_norm" / "qm9_alpha@qm40qp" / "sum_linear")
    yp_sm = load_5seed_mean(RUNS_DIR / "X5-Qp" / "qm9_alpha@qm40qp" / "cp_sum")
    yp_bn = load_5seed_mean(RUNS_DIR / "X5-Qp" / "qm9_alpha@qm40qp" / "cp_sumlinbn")

    # 22 qualified heavy-atom bins (count >= 50) for Fig 1b
    bins_fig1 = []
    for n_val in sorted(np.unique(n_heavy)):
        mask = n_heavy == n_val
        cnt = int(mask.sum())
        if cnt < 50:
            continue
        bins_fig1.append({
            "n_heavy": int(n_val),
            "count": cnt,
            "y_true_med": float(np.median(y_true[mask])),
            "sum_med": float(np.median(yp_sm[mask])),
            "sum_p10": float(np.percentile(yp_sm[mask], 10)),
            "sum_p90": float(np.percentile(yp_sm[mask], 90)),
            "fl_med": float(np.median(yp_fl[mask])),
            "bn_med": float(np.median(yp_bn[mask])),
            "bf_med": float(np.median(yp_bf[mask])),
            "bf_p10": float(np.percentile(yp_bf[mask], 10)),
            "bf_p90": float(np.percentile(yp_bf[mask], 90)),
        })

    # Stratified subsample (1800 pts) for light background scatter
    rng = np.random.default_rng(2027)
    idx_list = []
    for n_val in sorted(np.unique(n_heavy)):
        m_idx = np.where(n_heavy == n_val)[0]
        if len(m_idx) < 50:
            continue
        take = min(len(m_idx), 80)
        idx_list.append(rng.choice(m_idx, size=take, replace=False))
    sc_idx = np.concatenate(idx_list)

    # Z1 6-bin per-atom mean for bias_free_sum_mlp (to overlay on Fig 2b!)
    z1_specs = [("12", [12]), ("15", [15]), ("25", [25]), ("30", [30]), ("35", [35]), ("36-37", [36, 37])]
    bf_pa_bins = {}
    for lbl, ns in z1_specs:
        mask = np.isin(n_heavy, ns)
        bf_pa_bins[lbl] = float(np.mean(yp_bf[mask] / n_heavy[mask]))

    # Train per-atom mean for bias_free_sum_mlp (using id_preds as proxy for QM9 <=9 distribution)
    id_df = df[df["split"] == "id"].reset_index(drop=True)
    nh_id = id_df["n_heavy"].to_numpy(dtype=float)
    bf_id_preds = np.mean(
        [pd.read_csv(RUNS_DIR / "ExpV6_biasfree_cp" / "qm9_alpha@qm40qp" / "bias_free_sum_mlp" / f"seed{s}" / "id_preds.csv")["y"].to_numpy(dtype=float) for s in range(5)],
        axis=0,
    )
    bf_pa_train = float(np.mean(bf_id_preds / nh_id))

    cache = {
        "bins_fig1": bins_fig1,
        "scatter": {
            "y_true": y_true[sc_idx].tolist(),
            "y_sum": yp_sm[sc_idx].tolist(),
            "y_bf": yp_bf[sc_idx].tolist(),
        },
        "bf_pa_train": bf_pa_train,
        "bf_pa_bins": bf_pa_bins,
    }
    CACHE_JSON.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"Wrote cache {CACHE_JSON}")
    return cache


# =============================================================================
# FIGURE 1: Branch A Conceptual Schematic + Real QM9->QM40 Polarizability Scatter
# =============================================================================
def make_fig1(stats_v4: dict, bf_cp: dict, c2: dict, cache: dict) -> None:
    fig = plt.figure(figsize=(6.75, 2.62))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.40, 0.60], wspace=0.13)

    # --- Panel (a): Encoder -> Sum pooling -> two readout branches ---
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0.0, 8.0)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec, lw=1.0, tc=C_DARK, sc="#364758", ls="-",
            tfs=5.9, sfs=5.2, ty=0.70, sy=0.30):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * ty, title, ha="center", va="center",
                fontsize=tfs, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * sy, sub, ha="center", va="center",
                fontsize=sfs, color=sc, zorder=4, linespacing=1.25)

    def arrow(x0, y0, x1, y1, color=C_SLATE, lw=1.05):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>,head_length=0.30,head_width=0.15",
                            color=color, lw=lw, shrinkA=0, shrinkB=0),
            zorder=2,
        )

    # Shared trunk: Encoder -> Sum pooling
    box(0.05, 5.35, 3.15, 2.30, "Encoder", "atom\nembeddings $h_v$", C3_MISTMINT, C1_MINT,
        lw=0.95, tfs=6.0, sfs=5.0, ty=0.74, sy=0.32)
    arrow(3.27, 6.50, 3.80, 6.50, color=C_SLATE)
    box(3.86, 5.35, 6.65, 2.30, "Sum pooling", r"$z_G=\sum_v h_v = n_G\bar{h}_G$",
        C2_LIGHTMINT, C_MINT_MID, lw=1.05, tfs=6.0, sfs=5.5)

    # Two branches
    arrow(5.55, 5.28, 3.25, 3.62, color=C_CORAL_MID, lw=1.20)
    arrow(8.80, 5.28, 7.85, 3.62, color=C_MINT_DEEP, lw=1.55)

    box(0.05, 0.35, 5.05, 3.20, "Biased readout",
        "Bias contribution\nper atom decays\nas $O(1/n)$",
        C4_LIGHTPINK, C6_CORAL, lw=1.25, tc=C_CORAL_DEEP, sc=C_CORAL_DARK,
        tfs=5.9, sfs=5.2, ty=0.78, sy=0.34)
    box(5.50, 0.35, 5.05, 3.20, "Bias-free MLP",
        r"$f(cz)=c\,f(z)$" + "\n" + r"for $c>0$",
        C1_MINT, C_MINT_DEEP, lw=1.65, tc=C_MINT_DARK, sc=C_DARK,
        tfs=5.9, sfs=5.4, ty=0.78, sy=0.36)


    # --- Panel (b): QM9 -> QM40 polarizability, binned summaries over 99,235 molecules ---
    ax_b = fig.add_subplot(gs[0, 1])
    bins = sorted(cache["bins_fig1"], key=lambda b: b["y_true_med"])
    bx = np.array([b["y_true_med"] for b in bins])
    bs_med = np.array([b["sum_med"] for b in bins])
    bs_lo = np.array([b["sum_p10"] for b in bins])
    bs_hi = np.array([b["sum_p90"] for b in bins])
    bfl_med = np.array([b["fl_med"] for b in bins])
    bbf_med = np.array([b["bf_med"] for b in bins])
    bbf_lo = np.array([b["bf_p10"] for b in bins])
    bbf_hi = np.array([b["bf_p90"] for b in bins])

    lim = (85, 355)
    xx = np.linspace(lim[0], lim[1], 100)
    ax_b.plot(xx, xx, color=C_SLATE, ls="-", lw=0.90, zorder=2, label=r"$y=x$")

    ax_b.fill_between(bx, bs_lo, bs_hi, color=C5_SOFTPINK, alpha=0.50, zorder=3, lw=0)
    ax_b.fill_between(bx, bbf_lo, bbf_hi, color=C2_LIGHTMINT, alpha=0.75, zorder=3, lw=0)

    sl_s = stats_v4["fig1_real_qm40_alpha"]["slopes"]["sum"]["mean"]
    r_s = stats_v4["fig1_real_qm40_alpha"]["rmses"]["sum"]["mean"]
    sl_fl = c2["qm9_alpha@qm40qp"]["sum_linear"]["ood_slope_mean"]
    sl_bf = bf_cp["qm9_alpha@qm40qp"]["bias_free_sum_mlp"]["ood_slope_mean"]
    r_bf = bf_cp["qm9_alpha@qm40qp"]["bias_free_sum_mlp"]["ood_rmse_mean"]
    red = 100.0 * (1.0 - r_bf / r_s)

    ax_b.plot(bx, bs_med, color=C_CORAL_MID, lw=1.90, ls="-", marker="o", ms=2.0,
              mec="white", mew=0.30, zorder=5, label=f"sum-MLP ({sl_s:.2f})")
    ax_b.plot(bx, bfl_med, color=C_CORAL_DEEP, lw=1.00, ls="--", marker="o", ms=1.7,
              mec="white", mew=0.25, zorder=6, label=f"sum-Lin, free bias ({sl_fl:.2f})")
    ax_b.plot(bx, bbf_med, color=C_MINT_DEEP, lw=1.90, ls="-", marker="o", ms=2.0,
              mec="white", mew=0.30, zorder=8, label=f"sum-MLP-0, bias-free ({sl_bf:.2f})")

    ax_b.text(92, 348, "RMSE on all molecules", ha="left", va="top",
              fontsize=5.1, color=C_SLATE)
    ax_b.text(92, 334, f"{r_s:.1f} → {r_bf:.2f} (−{red:.1f}%)", ha="left", va="top",
              fontsize=6.3, fontweight="bold", color=C_MINT_DARK)

    ax_b.set_xlim(*lim)
    ax_b.set_ylim(*lim)
    ax_b.set_xlabel(r"True QM40 polarizability $\alpha$ ($a_0^3$)", labelpad=2)
    ax_b.set_ylabel(r"Predicted $\hat{\alpha}$ ($a_0^3$)", labelpad=2)
    leg = ax_b.legend(loc="lower right", fontsize=5.35, handlelength=1.55, handletextpad=0.35,
                      frameon=True, facecolor="white", edgecolor=C2_LIGHTMINT, framealpha=0.95,
                      borderpad=0.30, labelspacing=0.30,
                      title="Slope on all 99,235 molecules", title_fontsize=4.9)
    leg.get_title().set_color(C_SLATE)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.97, bottom=0.215)
    for a_, s_ in ((ax, "(a) Two readouts after sum pooling"),
                   (ax_b, "(b) Chemprop | QM9 (≤9) → QM40 (10–37 heavy atoms)")):
        pos = a_.get_position()
        fig.text(pos.x0 + pos.width / 2, 0.015, s_, ha="center", va="bottom",
                 fontsize=6.6, fontweight="bold", color=C_DARK)
    save_fig(fig, "fig1_v6_overview")


# =============================================================================
# FIGURE 2: 3-Panel Mechanism Autopsy (ReLU Shutdown/Wake-Up, Skeleton, Intercept)
# =============================================================================
def make_fig2(c1: dict, diag_cp: dict, diag_gine: dict, cache: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.66), gridspec_kw={"width_ratios": [1.0, 1.06, 1.14], "wspace": 0.30})

    # --- Panel (a): ReLU Active-Unit Collapse vs. Dead-Unit Wake-Up vs. GINE Mode 2 ---
    ax = axes[0]
    bin_labels = ["Tr\n($\\leq$9)", "12", "15", "25", "30", "35", "36–37"]
    bin_keys = ["12", "15", "25", "30", "35", "36-37"]
    x = np.arange(len(bin_labels))

    c1_sum = c1["X5_Qp_QM9_to_QM40"]["alpha"]["cp_sum"]
    c1_bn = c1["X5_Qp_QM9_to_QM40"]["alpha"]["cp_sumbn"]
    g_mech = diag_gine["gine_sum_mlp_mech_and_surgery"]["qm9_alpha@qm40qp"]["mechanism"]

    act_sum = [c1_sum["active_frac_train"]["mean"] * 100] + [c1_sum["bins"][k]["active_frac"]["mean"] * 100 for k in bin_keys]
    act_sum_sd = [c1_sum["active_frac_train"]["std"] * 100] + [c1_sum["bins"][k]["active_frac"]["std"] * 100 for k in bin_keys]

    act_bn = [c1_bn["active_frac_train"]["mean"] * 100] + [c1_bn["bins"][k]["active_frac"]["mean"] * 100 for k in bin_keys]
    act_bn_sd = [c1_bn["active_frac_train"]["std"] * 100] + [c1_bn["bins"][k]["active_frac"]["std"] * 100 for k in bin_keys]

    act_gine = [g_mech["active_frac_train"]["mean"] * 100] + [g_mech["active_frac_ood"]["mean"] * 100] * len(bin_keys)

    ax.axvspan(-0.4, 0.45, color=C3_MISTMINT, alpha=0.95, zorder=0)
    ax.plot(x, act_sum, color=C_CORAL_MID, marker="o", mfc=C6_CORAL, mec=C_CORAL_DEEP, mew=0.6,
            ms=3.6, lw=1.65, label="Chemprop sum-MLP")
    ax.fill_between(x, np.array(act_sum) - np.array(act_sum_sd), np.array(act_sum) + np.array(act_sum_sd),
                    color=C5_SOFTPINK, alpha=0.55, zorder=1)
    ax.plot(x, act_bn, color=C_CORAL_DEEP, marker="s", mfc=C5_SOFTPINK, mec=C_CORAL_DEEP, mew=0.6,
            ms=3.2, lw=1.40, ls="--", label="Chemprop sum-BN-MLP")
    ax.fill_between(x, np.array(act_bn) - np.array(act_bn_sd), np.array(act_bn) + np.array(act_bn_sd),
                    color=C4_LIGHTPINK, alpha=0.65, zorder=1)
    ax.plot(x, act_gine, color=C_MINT_DEEP, marker="^", mfc=C1_MINT, mec=C_MINT_DARK, mew=0.6,
            ms=3.4, lw=1.35, ls=":", label="GINE sum-MLP")

    ax.annotate("Bias share:\n0.34$\\to$0.18", xy=(3.0, act_sum[3] - 0.6), xytext=(4.05, 8.8),
                fontsize=5.25, fontweight="bold", color=C_CORAL_DEEP, ha="center",
                arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.11", color=C_CORAL_MID, lw=0.80))
    ax.annotate("+29% dead\nwake-up", xy=(2.95, act_bn[3] + 0.5), xytext=(1.60, 35.8),
                fontsize=5.25, fontweight="bold", color=C_CORAL_DARK, ha="center",
                arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.11", color=C_CORAL_DEEP, lw=0.80))

    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels, fontsize=5.7)
    ax.set_ylim(-2.0, 59.0)
    ax.set_xlabel("Heavy-atom size bin ($n$)", labelpad=2)
    ax.set_ylabel("Active ReLU units (%)", labelpad=2)
    ax.legend(loc="upper left", fontsize=5.15, handlelength=1.35, frameon=True,
              facecolor="white", edgecolor=C2_LIGHTMINT, framealpha=0.95, borderpad=0.22)
    ax.set_title("(a) ReLU shutdown vs. single cone", y=-0.34, fontsize=6.6, fontweight="bold", color=C_DARK)

    # --- Panel (b): Per-Atom Decay Toward Bias-Free Skeleton (QM40 alpha) ---
    ax = axes[1]
    z1 = diag_cp["z1_skeleton"]["qm9_alpha@qm40qp"]["cp_sum"]
    true_pa = [z1["train_true_pa_mean"]["mean"]] + [z1["bins"][k]["true_pa_mean"]["mean"] for k in bin_keys]
    orig_pa = [z1["train_orig_pa_mean"]["mean"]] + [z1["bins"][k]["orig_pa_mean"]["mean"] for k in bin_keys]
    orig_sd = [z1["train_orig_pa_mean"]["std"]] + [z1["bins"][k]["orig_pa_mean"]["std"] for k in bin_keys]
    skel_pa = [z1["train_skel_pa_mean"]["mean"]] + [z1["bins"][k]["skel_pa_mean"]["mean"] for k in bin_keys]
    skel_sd = [z1["train_skel_pa_mean"]["std"]] + [z1["bins"][k]["skel_pa_mean"]["std"] for k in bin_keys]
    bf_pa = [cache["bf_pa_train"]] + [cache["bf_pa_bins"][k] for k in bin_keys]

    ax.axvspan(-0.4, 0.45, color=C3_MISTMINT, alpha=0.95, zorder=0)
    ax.plot(x, true_pa, color=C_SLATE, ls="--", lw=1.20, label=r"True $\alpha / n$")
    ax.plot(x, bf_pa, color=C_MINT_DEEP, marker="D", mfc=C1_MINT, mec=C_MINT_DARK, mew=0.6,
            ms=3.2, lw=1.65, label=r"sum-MLP-0")
    ax.plot(x, orig_pa, color=C_CORAL_MID, marker="o", mfc=C6_CORAL, mec=C_CORAL_DEEP, mew=0.6,
            ms=3.5, lw=1.65, label=r"sum-MLP $\hat{\alpha}/n$")
    ax.fill_between(x, np.array(orig_pa) - np.array(orig_sd), np.array(orig_pa) + np.array(orig_sd),
                    color=C5_SOFTPINK, alpha=0.52, zorder=1)
    ax.plot(x, skel_pa, color=C_CORAL_DEEP, marker="s", mfc=C4_LIGHTPINK, mec=C_CORAL_DEEP, mew=0.6,
            ms=3.0, lw=1.40, ls="-.", label=r"Skeleton $\psi^\circ(\bar{h})$")
    ax.fill_between(x, np.array(skel_pa) - np.array(skel_sd), np.array(skel_pa) + np.array(skel_sd),
                    color=C4_LIGHTPINK, alpha=0.65, zorder=1)

    ax.annotate("Prop. 3.1: $O(1/n)$ decay\n$\\to \\psi^\\circ$ ($r=0.924$)",
                xy=(5.0, orig_pa[5] + 0.14), xytext=(4.15, 7.30),
                fontsize=5.2, fontweight="bold", color=C_CORAL_DEEP, ha="center",
                arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.11", color=C_CORAL_MID, lw=0.85))

    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels, fontsize=5.7)
    ax.set_ylim(0.7, 11.4)
    ax.set_xlabel("Heavy-atom size bin ($n$)", labelpad=2)
    ax.set_ylabel(r"Per-atom $\alpha / n$ ($a_0^3$/atom)", labelpad=2)
    ax.legend(loc="lower center", fontsize=5.0, handlelength=1.25, columnspacing=0.65, handletextpad=0.3,
              frameon=True, facecolor="white", edgecolor=C2_LIGHTMINT, framealpha=0.95, borderpad=0.22, ncol=2)
    ax.set_title("(b) Decay toward bias-free skeleton", y=-0.34, fontsize=6.6, fontweight="bold", color=C_DARK)

    # --- Panel (c): Effective Intercept Share |b_eff| / y_tr (5 seeds, 7 tasks) ---
    ax = axes[2]
    tks = [
        ("qm9_alpha@sizeood", "QM9\n$\\alpha$"),
        ("qm9_cv@sizeood", "QM9\n$C_v$"),
        ("qm9_zpve@sizeood", "QM9\nZPVE"),
        ("10k_mr@sizeood", "10k\nMR"),
        ("qm9_alpha@qm40qp", "QM40\n$\\alpha$"),
        ("qm9_cv@qm40qp", "QM40\n$C_v$"),
        ("qm9_zpve@qm40qp", "QM40\nZPVE"),
    ]
    z2 = diag_cp["z2_intercept"]
    idx = np.arange(len(tks))
    w = 0.27
    v_fl = [z2[k]["sum_linear"]["abs_b_eff_over_ytr_mean"]["mean"] * 100 for k, _ in tks]
    v_bn = [z2[k]["cp_sumlinbn"]["abs_b_eff_over_ytr_mean"]["mean"] * 100 for k, _ in tks]
    v_nb = [z2[k]["sum_linear_nobias"]["abs_b_eff_over_ytr_mean"]["mean"] * 100 for k, _ in tks]

    ax.axvspan(3.5, 6.65, color=C3_MISTMINT, alpha=0.80, zorder=0)
    ax.axvline(3.5, color=C1_MINT, ls="--", lw=0.80, zorder=1)
    ax.bar(idx - w, v_fl, width=w, color=C6_CORAL, edgecolor=C_CORAL_MID, lw=0.55, label="sum-Lin", zorder=3)
    ax.bar(idx, v_bn, width=w, color=C1_MINT, edgecolor=C_MINT_MID, lw=0.55, label="sum-BN-Lin", zorder=3)
    ax.bar(idx + w, [max(v, 0.9) for v in v_nb], width=w, color=C_MINT_DEEP, edgecolor=C_MINT_DARK, lw=0.45, label="sum-Lin-0 (0%)", zorder=3)

    ax.text(3.0, 114.5, r"$\cos(\mathbf{1}, \mathrm{col}(Z)) \geq 0.993$; BN centers $\tilde{Z}$ ($\cos\!=\!0$)",
            ha="center", va="top", fontsize=5.1, color=C_MINT_DARK,
            bbox=dict(boxstyle="round,pad=0.20", fc=C2_LIGHTMINT, ec=C1_MINT, lw=0.55))
    ax.text(1.5, 96.0, "within-dataset size", ha="center", va="center", fontsize=5.0, color=C_SLATE, style="italic")
    ax.text(5.0, 96.0, "QM9$\\to$QM40", ha="center", va="center", fontsize=5.0, color=C_MINT_DEEP, style="italic")

    ax.set_xticks(idx)
    ax.set_xticklabels([lbl for _, lbl in tks], fontsize=5.55)
    ax.set_ylim(0, 119)
    ax.set_xlim(-0.55, 6.60)
    ax.set_ylabel(r"$|b_{\mathrm{eff}}| \,/\, \bar{y}_{\mathrm{tr}}$ (%)", labelpad=2)
    ax.set_xlabel("Core size-extrapolation task", labelpad=2)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.80), fontsize=5.0, handlelength=1.15,
              frameon=True, facecolor="white", edgecolor=C2_LIGHTMINT, framealpha=0.95, borderpad=0.20)
    ax.set_title("(c) Intercept–size collinearity", y=-0.34, fontsize=6.6, fontweight="bold", color=C_DARK)

    fig.subplots_adjust(left=0.06, right=0.99, top=0.96, bottom=0.25)
    save_fig(fig, "fig2_v6_mechanism")


# =============================================================================
# FIGURE 3: ID vs OOD Pareto Frontier — Eliminating the ID–OOD Tradeoff
# =============================================================================
def make_fig3(stats_v4: dict, bf_cp: dict, diag_cp: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.62), gridspec_kw={"wspace": 0.34})

    panels = [
        ("qm9_cv@qm40qp", "QM9$\\to$QM40 $C_v$", "cal/(mol$\\cdot$K)", (0.93, 1.38), (0.65, 65.0)),
        ("qm9_zpve@qm40qp", "QM9$\\to$QM40 ZPVE", "Eh", (0.92, 1.88), (0.0020, 0.18)),
        ("qm9_zpve@sizeood", "QM9 ZPVE ($\\leq 8\\to 9$)", "Eh", (0.92, 1.82), (0.00045, 0.0075)),
    ]

    for pi, (tk, title, unit, xlim, ylim) in enumerate(panels):
        ax = axes[pi]
        z5 = diag_cp["z5_surgery"][tk]["cp_sum"]
        orig_id = z5["orig"]["id_rmse"]["mean"]
        orig_ood = z5["orig"]["ood_rmse"]["mean"]

        if tk.endswith("@sizeood"):
            r_bn = stats_v4["table2_x4"][tk]["readouts"]["cp_sumlinbn"]
        else:
            prop = tk.split("@")[0].replace("qm9_", "")
            r_bn = stats_v4["table5_x5"]["X5-Qp"][prop]["readouts"]["cp_sumlinbn"]
        bn_id = r_bn["id_rmse"]["mean"]
        bn_ood = r_bn["ood_rmse"]["mean"]

        bf = bf_cp[tk]["bias_free_sum_mlp"]
        ur = z5["ungated"]["frozen_ridge_affine"]
        sg = z5["size_gated"]["frozen_ridge_affine"]
        rg = z5["rad_gated"]["frozen_ridge_affine"]

        pts = [
            ("Original sum-MLP", orig_id / orig_id, orig_ood, C6_CORAL, C_CORAL_DEEP, "o", 56, 6),
            ("sum-BN-Lin", bn_id / orig_id, bn_ood, C5_SOFTPINK, C_CORAL_MID, "s", 52, 6),
            ("Ungated frozen ridge", ur["id_rmse"]["mean"] / orig_id, ur["ood_rmse"]["mean"], C4_LIGHTPINK, C_SLATE, "D", 44, 6),
            ("sum-MLP-0", bf["id_rmse_mean"] / orig_id, bf["ood_rmse_mean"], C_MINT_DEEP, "white", "*", 90, 9),
            ("Radial-gated ridge", rg["id_rmse"]["mean"] / orig_id, rg["ood_rmse"]["mean"], C_MINT_MID, "white", "P", 52, 7),
            ("Size-gated ridge", sg["id_rmse"]["mean"] / orig_id, sg["ood_rmse"]["mean"], C1_MINT, C_MINT_DARK, "^", 68, 8),
        ]

        ax.axvline(1.0, color=C1_MINT, ls=":", lw=0.95, zorder=1)
        ax.axvspan(xlim[0], 1.005, color=C3_MISTMINT, alpha=0.90, zorder=0)

        for lbl, px, py, col, ec, mk, sz, zo in pts:
            ax.scatter([px], [py], color=col, marker=mk, s=sz, edgecolors=ec, linewidths=0.75,
                       zorder=zo, label=lbl if pi == 0 else None)

        # Downward zero-retrain arrow from orig sum-MLP to size_gated ridge
        red_pct = sg["ood_reduction_vs_orig"]["mean"] * 100
        ax.annotate(
            "", xy=(1.0, sg["ood_rmse"]["mean"] * 1.24), xytext=(1.0, orig_ood * 0.78),
            arrowprops=dict(arrowstyle="-|>,head_length=0.30,head_width=0.15", color=C_MINT_DEEP, lw=1.35),
            zorder=5,
        )
        y_mid = np.sqrt(orig_ood * sg["ood_rmse"]["mean"])
        ax.text(1.035, y_mid * 1.02, f"Zero retrain\n−{red_pct:.1f}% OOD\n0.0% ID loss",
                fontsize=5.35, fontweight="bold", color=C_MINT_DARK, va="center", ha="left",
                bbox=dict(boxstyle="round,pad=0.22", fc=C3_MISTMINT, ec=C1_MINT, lw=0.65, alpha=0.95))

        if "zpve" in tk:
            inc = (bn_id / orig_id - 1.0) * 100
            ax.annotate(f"+{inc:.0f}% ID", xy=(bn_id / orig_id, bn_ood),
                        xytext=(bn_id / orig_id - 0.14, bn_ood * 2.25),
                        fontsize=5.3, color=C_CORAL_DEEP, fontweight="bold", ha="center",
                        arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.10", color=C_CORAL_MID, lw=0.80))

        if tk == "qm9_zpve@sizeood":
            ax.annotate("Radial gate\n(1-atom overlap)",
                        xy=(rg["id_rmse"]["mean"] / orig_id + 0.02, rg["ood_rmse"]["mean"]),
                        xytext=(1.44, 0.0044),
                        fontsize=5.15, color=C_MINT_DEEP, ha="center", va="center",
                        arrowprops=dict(arrowstyle="-|>,head_length=0.20,head_width=0.10", color=C_MINT_MID, lw=0.75))

        ax.set_yscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("ID RMSE / ID(sum-MLP) ($\\downarrow$)", labelpad=2)
        if pi == 0:
            ax.set_ylabel("OOD RMSE (log scale, $\\downarrow$)", labelpad=2)
        else:
            ax.set_ylabel(f"OOD RMSE ({unit})", labelpad=1.5)
        ax.set_title(f"({'abc'[pi]}) {title}", y=-0.32, fontsize=6.65, fontweight="bold", color=C_DARK)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.02),
               ncol=3, fontsize=5.85, handletextpad=0.30, columnspacing=1.25,
               frameon=True, facecolor="white", edgecolor=C2_LIGHTMINT, framealpha=0.95)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.23)
    save_fig(fig, "fig3_v6_surgery_pareto")


# =============================================================================
# FIGURE 4: QM9->QM40 22-Bin Scaling Trajectories Across Full Homogeneity Family
# =============================================================================
def build_or_load_fig4_cache() -> dict:
    if CACHE4_JSON.is_file():
        return json.loads(CACHE4_JSON.read_text(encoding="utf-8"))

    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_delta_learning_expa1 import fill_x5_truth, load_raw_truth_maps  # type: ignore

    qm9_t, qm40_t = load_raw_truth_maps()
    a2_meta = json.loads((RES_DIR / "per_atom_expa2_v5.json").read_text(encoding="utf-8"))["tasks"]
    t3_meta = json.loads((RES_DIR / "equal_budget_v6.json").read_text(encoding="utf-8"))["tasks"]

    out = {"targets": {}}
    for prop in ("alpha", "cv", "zpve"):
        tk = f"qm9_{prop}@qm40qp"
        df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
        df = fill_x5_truth(df, prop, qm9_t, qm40_t)
        ood = df[df["split"] == "ood"].reset_index(drop=True)
        y_true = ood["y"].to_numpy(dtype=np.float64)
        n_heavy = ood["n_heavy"].to_numpy(dtype=int)

        c_a2 = a2_meta[tk]["selection"]["best_cfg"]
        c_bf = t3_meta[tk]["bias_free_sum_mlp"]["selection"]["best_cfg"]

        # Qualified heavy-atom bins: 12..35 individual + 36-37 combined (22 bins, matching v4 Fig 2)
        bin_defs = [(str(n), [n]) for n in range(12, 36)] + [("36-37", [36, 37])]
        bin_x = [float(n) for n in range(12, 36)] + [36.5]
        masks = [np.isin(n_heavy, ns) for _, ns in bin_defs]
        # Keep only bins with >= 50 molecules
        keep = [i for i, m in enumerate(masks) if int(m.sum()) >= 50]
        bin_x = [bin_x[i] for i in keep]
        masks = [masks[i] for i in keep]

        model_dirs = {
            "sum_mlp": RUNS_DIR / "X5-Qp" / tk / "cp_sum",
            "sum_linear": RUNS_DIR / "ExpC2_norm" / tk / "sum_linear",
            "sum_bn_linear": RUNS_DIR / "X5-Qp" / tk / "cp_sumlinbn",
            "bias_free_t3": RUNS_DIR / "ExpV6_equal_budget" / tk / "bias_free_sum_mlp" / f"cfg{c_bf}",
            "per_atom_a2": RUNS_DIR / "ExpA2_per_atom" / tk / f"cfg{c_a2}",
            "delta_sumlinbn": RUNS_DIR / "ExpA1_delta" / tk / "delta_sumlinbn",
        }

        series = {}
        for mname, mdir in model_dirs.items():
            seed_bins = []
            for s in range(5):
                yp = pd.read_csv(mdir / f"seed{s}" / "ood_preds.csv")["y"].to_numpy(dtype=np.float64)
                b_rmses = [float(np.sqrt(np.mean((yp[m] - y_true[m]) ** 2))) for m in masks]
                seed_bins.append(b_rmses)
            arr = np.asarray(seed_bins, dtype=np.float64)
            mean_v = arr.mean(axis=0)
            std_v = arr.std(axis=0, ddof=1)
            growth_g = float(np.mean(arr[:, -1] / arr[:, 0]))
            series[mname] = {
                "mean": mean_v.tolist(),
                "std": std_v.tolist(),
                "growth_g": growth_g,
            }

        out["targets"][prop] = {"bin_x": bin_x, "series": series}

    CACHE4_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote cache {CACHE4_JSON}")
    return out


def make_fig4(cache4: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.68), gridspec_kw={"wspace": 0.28})

    specs = [
        ("alpha", r"Polarizability $\alpha$ ($a_0^3$)", 17.3, r"Env. ridge ($r{=}1$: 17.3)", (1.8, 220.0), None),
        ("cv", r"Heat capacity $C_v$ (cal/mol$\cdot$K)", 4.95, r"Env. ridge ($r{=}1$: 4.95)", (0.28, 85.0), None),
        ("zpve", r"Zero-point energy ZPVE (Eh)", 0.00186, r"$r{=}0$ ridge (0.00186)", (0.00042, 0.26), 0.00163),
    ]

    # Filled markers = pre-registered (P); hollow markers = exploratory (E) / extended (P*)
    styles = [
        ("sum_mlp", "sum-MLP (E)", C_CORAL_MID, "--", 1.60, 5, "o", False, 3.1),
        ("sum_linear", "sum-Lin (P*)", C_CORAL_DEEP, ":", 1.75, 5, "s", False, 2.9),
        ("sum_bn_linear", "sum-BN-Lin (E)", C1_MINT, "-", 1.65, 6, "^", False, 3.2),
        ("bias_free_t3", "sum-MLP-0 (P)", C_MINT_DEEP, "-", 1.85, 8, "D", True, 3.3),
        ("per_atom_a2", "per-atom mean (E)", C_MINT_MID, "-.", 1.50, 7, "v", False, 3.1),
        ("delta_sumlinbn", r"$\Delta$ + sum-BN-Lin (E)", C_MINT_DARK, "-", 1.70, 9, "o", False, 3.0),
    ]

    for pi, (prop, title, ridge_val, ridge_lbl, ylim, expl_h_val) in enumerate(specs):
        ax = axes[pi]
        t = cache4["targets"][prop]
        bx = np.asarray(t["bin_x"], dtype=float)
        sr = t["series"]

        # Shade QM9 training size regime (<=9) on far left
        ax.axvspan(6.5, 9.5, color=C3_MISTMINT, alpha=0.95, zorder=0)
        ax.axvline(9.5, color=C1_MINT, ls=":", lw=0.90, zorder=1)
        ax.text(8.0, ylim[1] * 0.72, "QM9\n$\\leq$9", ha="center", va="top",
                fontsize=5.2, color=C_MINT_DEEP, linespacing=1.10)

        # Horizontal environment-count ridge reference
        ax.axhline(ridge_val, color=C_SLATE, ls=(0, (2, 2)), lw=0.95, zorder=2,
                   label="Atom/Env ridge (E)" if pi == 0 else None)
        if prop == "alpha":
            ax.text(29.8, ridge_val * 1.18, ridge_lbl, ha="right", va="bottom",
                    fontsize=5.0, color=C_SLATE)
        elif prop == "cv":
            ax.text(36.7, ridge_val * 1.18, ridge_lbl, ha="right", va="bottom",
                    fontsize=5.0, color=C_SLATE)
        else:  # zpve
            ax.text(36.9, ridge_val * 1.14, ridge_lbl, ha="right", va="bottom",
                    fontsize=4.9, color=C_SLATE,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.82), zorder=10)
            # Explicit-H atom-MLP reference line
            ax.axhline(expl_h_val, color=C_MINT_MID, ls=(0, (4, 1.5)), lw=1.10, zorder=3)
            ax.text(22.2, 0.00142, r"Expl.-H atom-MLP (0.00163)",
                    ha="center", va="top", fontsize=4.85, color=C_MINT_DEEP, fontweight="bold",
                    bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.86), zorder=10)

        for idx_s, (key, lbl, col, ls, lw, zo, mk, is_filled, msz) in enumerate(styles):
            y = np.asarray(sr[key]["mean"], dtype=float)
            sd = np.asarray(sr[key]["std"], dtype=float)
            mfc = col if is_filled else "white"
            mec = C_MINT_DARK if is_filled else col
            # Stagger marker offsets slightly so markers along adjacent curves stay legible
            mev = (idx_s % 3, 5)
            ax.plot(bx, y, color=col, ls=ls, lw=lw, zorder=zo,
                    marker=mk, markersize=msz, markerfacecolor=mfc,
                    markeredgecolor=mec, markeredgewidth=0.75, markevery=mev,
                    label=lbl if pi == 0 else None)
            if key == "sum_mlp":
                ax.fill_between(bx, np.maximum(y - sd, ylim[0] * 1.01), y + sd,
                                color=C5_SOFTPINK, alpha=0.45, linewidth=0, zorder=zo - 2)
            elif key in ("bias_free_t3", "delta_sumlinbn"):
                ax.fill_between(bx, np.maximum(y - sd, ylim[0] * 1.01), y + sd,
                                color=C2_LIGHTMINT, alpha=0.55, linewidth=0, zorder=zo - 2)

        # Growth factor callout for sum-MLP vs sum-MLP-0
        g_sum = sr["sum_mlp"]["growth_g"]
        g_bf = sr["bias_free_t3"]["growth_g"]
        ax.text(10.6, ylim[1] * 0.78, f"$g$ (MLP$\\to$MLP-0): {g_sum:.1f}$\\times\\to${g_bf:.1f}$\\times$",
                ha="left", va="top", fontsize=5.0, fontweight="bold", color=C_MINT_DARK,
                bbox=dict(boxstyle="round,pad=0.20", fc=C3_MISTMINT, ec=C1_MINT, lw=0.60, alpha=0.95))

        ax.set_yscale("log")
        ax.set_xlim(6.8, 37.5)
        ax.set_ylim(*ylim)
        ax.set_xticks([9, 15, 20, 25, 30, 35])
        ax.set_xlabel("Heavy-atom count ($n$)", labelpad=2)
        if pi == 0:
            ax.set_ylabel("QM40 OOD RMSE (log scale, $\\downarrow$)", labelpad=2)
        ax.set_title(f"({'abc'[pi]}) {title}", y=-0.32, fontsize=6.65, fontweight="bold", color=C_DARK)

    from matplotlib.lines import Line2D
    handles, labels = axes[0].get_legend_handles_labels()
    # Reorder so curve styles come first (6), followed by reference lines (2) -> symmetric 2x4 legend
    ridge_idx = labels.index("Atom/Env ridge (E)")
    ridge_h, ridge_l = handles.pop(ridge_idx), labels.pop(ridge_idx)
    handles.append(ridge_h)
    labels.append(ridge_l)
    handles.append(Line2D([0], [0], color=C_MINT_MID, ls=(0, (4, 1.5)), lw=1.15))
    labels.append("Explicit-H atom-MLP (E, ZPVE)")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 1.02),
               ncol=4, fontsize=5.35, handlelength=2.15, handletextpad=0.35, columnspacing=0.80,
               frameon=True, facecolor="white", edgecolor=C2_LIGHTMINT, framealpha=0.95)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.23)
    save_fig(fig, "fig4_v6_homog_scaling")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", default="1,2,3,4")
    args = ap.parse_args()
    figs = {x.strip() for x in args.figs.split(",") if x.strip()}

    apply_icml_style()
    stats_v4 = json.loads((RES_DIR / "revision_stats_v4.json").read_text(encoding="utf-8"))
    bf_cp = json.loads((RES_DIR / "biasfree_chemprop_v6.json").read_text(encoding="utf-8"))["tasks"]
    c2 = json.loads((RES_DIR / "norm_ablation_expc2_v5.json").read_text(encoding="utf-8"))["tasks"]
    c1 = json.loads((RES_DIR / "mechanism_expc1_v5.json").read_text(encoding="utf-8"))
    diag_cp = json.loads((RES_DIR / "icml_v6_diag_chemprop.json").read_text(encoding="utf-8"))
    diag_gine = json.loads((RES_DIR / "icml_v6_diag_gine.json").read_text(encoding="utf-8"))

    if figs & {"1", "2"}:
        cache = build_or_load_cache()
    if "1" in figs:
        make_fig1(stats_v4, bf_cp, c2, cache)
    if "2" in figs:
        make_fig2(c1, diag_cp, diag_gine, cache)
    if "3" in figs:
        make_fig3(stats_v4, bf_cp, diag_cp)
    if "4" in figs:
        cache4 = build_or_load_fig4_cache()
        make_fig4(cache4)


if __name__ == "__main__":
    main()
