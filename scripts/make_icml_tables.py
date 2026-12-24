#!/usr/bin/env python3
"""Deterministic single-source table generator for the ICML 2027 manuscript.

Reads ONLY locked JSON/CSV result artifacts:
  - results_abc/{ea.json, eb.json, ec.json, ea_tasks.csv, eb_tasks.csv, ec_tasks.csv}
  - results_icml/x8a/verdict.json
  - results_icml/x8b/verdict.json
  - results_icml/x8b_precheck/zpve_review_result.json
  - results_icml/h1_qualification/h1_qualification.json
  - results_icml/x6/x6_summary.json
  - results_gate/{gate1.json, gate2.json, gate3.json, gate3_runs.csv, gate4.json, gate4_runs.csv}
  - results_table_inputs/jci_tables.json

Outputs:
  - results_table_inputs/icml_tables_v1.json
  - icml/tables/icml_main_tables.md
  - icml/tables/icml_appendix_tables.md
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class Reader:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.hashes: dict[str, str] = {}

    def read_text(self, rel: str) -> str:
        p = self.root / rel
        b = p.read_bytes()
        self.hashes[rel] = sha256_bytes(b)
        return b.decode("utf-8-sig")

    def read_json(self, rel: str):
        return json.loads(self.read_text(rel), parse_float=Decimal)

    def read_csv(self, rel: str) -> list[dict[str, str]]:
        return list(csv.DictReader(io.StringIO(self.read_text(rel), newline="")))


def fmt_sig(val: Decimal | float | str, sig: int = 4) -> str:
    d = Decimal(str(val))
    if d == 0:
        return "0"
    adj = d.copy_abs().adjusted()
    q = Decimal(1).scaleb(adj - (sig - 1))
    r = d.quantize(q)
    if -6 <= adj <= 6:
        return format(r, "f")
    return format(r, "g")


def fmt_pct(frac: Decimal | float | str, signed: bool = True, digits: int = 1) -> str:
    d = Decimal(str(frac)) * Decimal(100)
    q = Decimal(10) ** (-digits)
    r = d.quantize(q)
    if signed and r > 0:
        return f"+{r}%"
    if r < 0:
        return f"−{abs(r)}%"
    return f"{r}%"


def fmt_ratio(val: Decimal | float | str, digits: int = 2) -> str:
    d = Decimal(str(val)).quantize(Decimal(10) ** (-digits))
    return f"{d}×"


def fmt_fixed(val: Decimal | float | str, digits: int = 3) -> str:
    d = Decimal(str(val)).quantize(Decimal(10) ** (-digits))
    if d < 0:
        return f"−{abs(d)}"
    return f"{d}"


def md_table(headers: list[str], rows: list[list[str]], aligns: list[str] | None = None) -> str:
    if aligns is None:
        aligns = ["---"] + ["---:"] * (len(headers) - 1)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def build_all(root: Path) -> dict:
    rd = Reader(root)
    ec_rows = {r["task"]: r for r in rd.read_csv("results_abc/ec_tasks.csv")}
    ea_rows = {r["task"]: r for r in rd.read_csv("results_abc/ea_tasks.csv")}
    eb_json = rd.read_json("results_abc/eb.json")

    x8a = rd.read_json("results_icml/x8a/verdict.json")
    x8b = rd.read_json("results_icml/x8b/verdict.json")
    zpve_rev = rd.read_json("results_icml/x8b_precheck/zpve_review_result.json")
    h1_qual = rd.read_json("results_icml/h1_qualification/h1_qualification.json")
    x6_sum = rd.read_json("results_icml/x6/x6_summary.json")

    g3 = rd.read_json("results_gate/gate3.json")
    g3_runs = rd.read_csv("results_gate/gate3_runs.csv")
    g4 = rd.read_json("results_gate/gate4.json")
    g4_runs = rd.read_csv("results_gate/gate4_runs.csv")
    jci = rd.read_json("results_table_inputs/jci_tables.json")

    # Compute Gate 3 addbn mean OOD and Gate 4 mean/sum/sumbnlin means from locked CSVs
    g3_means: dict[tuple[str, str], Decimal] = {}
    for tk in ["10k_hof", "10k_mr", "10k_logp", "qm9_alpha", "qm9_cv", "qm9_zpve"]:
        for rname in ["mean", "sum", "meanbn", "sumbn", "sumlinbn", "addbn"]:
            vals = [Decimal(r["ood"]) for r in g3_runs if r["task"] == tk and r["readout"] == rname]
            assert len(vals) == 3, f"Expected 3 seeds for {tk}/{rname}"
            g3_means[(tk, rname)] = sum(vals) / Decimal(3)

    g4_means: dict[tuple[str, str, str], tuple[Decimal, list[Decimal]]] = {}
    for mkey in ["g3d", "mbert"]:
        for tk in ["qm9_alpha@boom", "qm9_cv@boom", "qm9_zpve@boom"]:
            for rname in ["mean", "sum", "sumbnlin"]:
                vals = [Decimal(r["ood"]) for r in g4_runs if r["model"] == mkey and r["task"] == tk and r["readout"] == rname]
                assert len(vals) == 3, f"Expected 3 seeds for {mkey}/{tk}/{rname}"
                g4_means[(mkey, tk, rname)] = (sum(vals) / Decimal(3), vals)

    # 1. Table 1 (Main §5.1): E-C Composition Count Ablation on QM9 splits
    t1_tasks = [
        "qm9_alpha", "qm9_alpha@sizematch", "qm9_alpha@sizeood",
        "qm9_cv", "qm9_cv@sizematch", "qm9_cv@sizeood",
        "qm9_zpve", "qm9_zpve@sizematch", "qm9_zpve@sizeood",
    ]
    t1_rows_en = []
    for tk in t1_tasks:
        r = ec_rows[tk]
        t1_rows_en.append([
            f"`{tk}`",
            fmt_sig(r["mean"]),
            fmt_sig(r["mean_n"]),
            fmt_sig(r["mean_nh"]),
            fmt_sig(r["mean_ce"]),
            fmt_sig(r["mean_c"]),
            fmt_sig(r["sum"]),
            fmt_fixed(r["R_n"], 3),
            fmt_fixed(r["R_nh"], 3),
            fmt_fixed(r["R_ce"], 3),
            fmt_fixed(r["R_c"], 3),
        ])

    # 2. Table 2 (Main §5.2): X4 Fresh Chemprop Readouts (5 seeds)
    x4_tasks_main = [
        ("qm9_alpha", "orig"), ("qm9_alpha", "sizematch"), ("qm9_alpha", "sizeood"),
        ("qm9_cv", "orig"), ("qm9_cv", "sizematch"), ("qm9_cv", "sizeood"),
        ("qm9_zpve", "orig"), ("qm9_zpve", "sizematch"), ("qm9_zpve", "sizeood"),
        ("10k_mr", "orig"), ("10k_mr", "sizeood"),
        ("10k_hof", "orig"), ("10k_hof", "sizeood"),
    ]
    t2_rows_en = []
    x4_dict = x8a["verdict"]["X4"]["tasks"]
    for prop, sp in x4_tasks_main:
        key = prop if sp == "orig" else f"{prop}@{sp}"
        entry = x4_dict[key]
        rds = entry["readouts"]
        b_name = entry["best_baseline"]
        b_ood = rds[b_name]["ood_rmse"]
        lin_ood = rds["cp_sumlinbn"]["ood_rmse"]
        add_ood = rds["cp_addbn"]["ood_rmse"]
        gain_lin = Decimal(1) - lin_ood / b_ood
        gain_add = Decimal(1) - add_ood / b_ood
        b_short = "sum" if b_name == "cp_sum" else "sum+BN"
        t2_rows_en.append([
            f"`{key}`",
            f"{fmt_sig(rds['cp_sum']['ood_rmse'])} ({fmt_sig(rds['cp_sum']['id_rmse'], 3)})",
            f"{fmt_sig(rds['cp_sumbn']['ood_rmse'])} ({fmt_sig(rds['cp_sumbn']['id_rmse'], 3)})",
            f"**{fmt_sig(lin_ood)}** ({fmt_sig(rds['cp_sumlinbn']['id_rmse'], 3)})" if lin_ood < b_ood else f"{fmt_sig(lin_ood)} ({fmt_sig(rds['cp_sumlinbn']['id_rmse'], 3)})",
            f"**{fmt_sig(add_ood)}** ({fmt_sig(rds['cp_addbn']['id_rmse'], 3)})" if add_ood < b_ood else f"{fmt_sig(add_ood)} ({fmt_sig(rds['cp_addbn']['id_rmse'], 3)})",
            f"`{b_short}`",
            fmt_pct(gain_lin),
            fmt_pct(gain_add),
        ])

    # 3. Table 3 (Main §5.2): Gate 2 Equal-Budget Tuning
    t3_rows_en = []
    for r in jci["tables"]["4"]["rows"]:
        tk = r["task"]
        c = r["cells"]
        b_lbl = "sum" if c[4]["value"] == "sum" else "sum+BN"
        t3_rows_en.append([
            f"`{tk}`",
            fmt_sig(c[0]["value"]),
            fmt_sig(c[1]["value"]),
            f"**{fmt_sig(c[2]['value'])}**" if Decimal(c[5]["value"]) > 0 else fmt_sig(c[2]["value"]),
            f"**{fmt_sig(c[3]['value'])}**" if Decimal(c[6]["value"]) > 0 else fmt_sig(c[3]["value"]),
            f"`{b_lbl}`",
            fmt_pct(Decimal(c[5]["value"]) / Decimal(100)),
            fmt_pct(Decimal(c[6]["value"]) / Decimal(100)),
        ])

    # 4. Table 4 (Main §5.3): X3 Environment-Count Ridge vs Post-Sum Linear (13 primary splits)
    t4_order = [
        "qm9_alpha", "qm9_alpha@sizematch", "qm9_alpha@sizeood",
        "qm9_cv", "qm9_cv@sizematch", "qm9_cv@sizeood",
        "qm9_zpve", "qm9_zpve@sizematch", "qm9_zpve@sizeood",
        "10k_mr", "10k_mr@sizeood",
        "10k_hof", "10k_hof@sizeood",
    ]
    t4_rows_en = []
    x3_tasks = x8a["verdict"]["X3"]["tasks"]
    for tk in t4_order:
        it = x3_tasks[tk]
        unseen_pct = fmt_pct(it["ridge"]["unseen_environment_fraction"], signed=False, digits=1)
        t4_rows_en.append([
            f"`{tk}`",
            f"{fmt_sig(it['linear']['id_rmse'])}",
            f"{fmt_sig(it['ridge']['id_rmse'])}",
            f"**{fmt_sig(it['linear']['ood_rmse'])}**",
            f"{fmt_sig(it['ridge']['ood_rmse'])}",
            fmt_ratio(it["ratio_ridge_over_linear"], 2),
            unseen_pct,
        ])

    # 5. Table 5 (Main §5.4): X5 External & Large-Span Extrapolation (X5-Qp + X5-Ap)
    t5_rows_en = []
    for route_key, route_lbl_en in [
        ("X5-Qp", "`X5-Qp` (QM9→QM40)"),
        ("X5-Ap", "`X5-Ap` (QM40 ≤20→≥21)"),
    ]:
        rt = x8b["verdict"]["X5"]["routes"][route_key]
        ridge_map = {x["task"]: x for x in rt["ridge_descriptive_only"]}
        suffix = "qm40qp" if route_key == "X5-Qp" else "qm40ap"
        for prop, is_bound in [("alpha", False), ("cv", False), ("zpve", False), ("gap", True), ("homo", True)]:
            tk = f"qm9_{prop}@{suffix}"
            te = rt["tasks"][tk]
            rds = te["readouts"]
            b_name = te["best_baseline"]
            b_short = {"cp_sum": "sum", "cp_mean": "mean", "cp_sumbn": "sum+BN"}[b_name]
            b_ood = te["baseline_ood_rmse"]
            lin_ood = rds["cp_sumlinbn"]["ood_rmse"]
            add_ood = rds["cp_addbn"]["ood_rmse"]
            mean_ood = rds["cp_mean"]["ood_rmse"]
            rg_ood = ridge_map[tk]["ood_rmse"]
            rel_vs_b = fmt_pct(Decimal(1) - lin_ood / b_ood)
            slope_str = f"{fmt_fixed(rds['cp_sumlinbn']['prediction_slope'], 2)} / {fmt_fixed(rds[b_name]['prediction_slope'], 2)}"
            if "H-ED2" in te:
                g_lin = te["H-ED2"]["relative_growth_high_over_low"]["cp_sumlinbn"]
                g_b = te["H-ED2"]["relative_growth_high_over_low"][te["H-ED2"]["baseline"]]
                g_str = f"**{fmt_fixed(g_lin, 2)}** / {fmt_fixed(g_b, 2)}"
            else:
                g_str = "–"
            a_str = fmt_fixed(te["additive_gain_A"], 3)
            prop_disp_en = f"`{prop}`" + (" (bound.)" if is_bound else "")
            lin_cell = f"**{fmt_sig(lin_ood)}**" if not is_bound else fmt_sig(lin_ood)
            mean_cell = f"**{fmt_sig(mean_ood)}**" if is_bound else fmt_sig(mean_ood)
            t5_rows_en.append([
                route_lbl_en, prop_disp_en, fmt_sig(te["D"], 3),
                f"{fmt_sig(b_ood)} (`{b_short}`)", lin_cell, fmt_sig(add_ood),
                mean_cell, fmt_sig(rg_ood), rel_vs_b, slope_str, g_str, a_str,
            ])

    # 6. Table 6 (Main §5.5): Cross-Architecture Readout Transfer (Gate 4 & E-A)
    t6a_rows = []
    for model_key, model_lbl in [("g3d", "Graphormer-3D (3D atoms)"), ("mbert", "ModernBERT (SMILES tokens)")]:
        crit = g4["criteria"][model_key]
        for tk in ["qm9_alpha@boom", "qm9_cv@boom", "qm9_zpve@boom"]:
            c = crit[tk]
            m_mean, _ = g4_means[(model_key, tk, "mean")]
            m_sum, _ = g4_means[(model_key, tk, "sum")]
            m_lin, lin_seeds = g4_means[(model_key, tk, "sumbnlin")]
            n_better = sum(1 for v in lin_seeds if v < c["B"])
            prop_s = tk.split("@")[0].replace("qm9_", "")
            gain = Decimal(1) - c["sumbnlin"] / c["B"]
            ea_str = "–"
            if model_key == "mbert":
                er = ea_rows[tk]
                ea_str = f"{fmt_sig(er['atomsum'])} → {fmt_sig(er['atomsumbnlin'])} ({fmt_pct(er['I_lin_vs_mlp_atom'])})"
            t6a_rows.append([
                model_lbl, f"`{prop_s}`",
                fmt_sig(m_mean), fmt_sig(m_sum),
                f"**{fmt_sig(m_lin)}**" if c["ok"] else fmt_sig(m_lin),
                fmt_pct(gain), f"{n_better}/3", ea_str,
            ])

    # Appendix Table C.1: H1 Qualification & X4 Comparison
    app_h1_rows_en = []
    for r in h1_qual["rows"]:
        tk = r["task"]
        qual_en = "Yes" if r["qualified"] else ("No (under-trained)" if tk.startswith("10k_mr") else "No")
        app_h1_rows_en.append([
            f"`{tk}`",
            f"`{r['best_baseline_B']}`",
            fmt_sig(r["B_id_rmse"]),
            fmt_sig(r["h1_id_rmse"]),
            fmt_ratio(r["ratio_h1_id_over_B_id"], 2),
            fmt_sig(r["ols_size_ood_rmse"]),
            fmt_sig(r["h1_ood_rmse"]),
            fmt_sig(r["linear_ood_rmse"]),
            fmt_ratio(x4_dict[tk]["rho"], 2),
            qual_en,
        ])

    # Appendix Table D.1: X6 Expressive / Learnable Pooling
    x6_order = [
        "qm9_alpha", "qm9_alpha@sizeood",
        "qm9_cv", "qm9_cv@sizeood",
        "qm9_zpve", "qm9_zpve@sizeood",
        "10k_hof", "10k_mr", "10k_logp",
    ]
    x6_tasks_dict = x6_sum["analyzer_describe_x6"]["tasks"]
    app_x6_rows_en = []
    k_b_cnt, k_lin_cnt = 0, 0
    for tk in x6_order:
        te = x6_tasks_dict[tk]
        lr = te["learned_readouts"]
        best_x6 = min(lr[h]["ood_rmse"] for h in ("cp_max", "cp_pma", "cp_multiagg"))
        if tk != "10k_logp":
            b_name = te["best_x4_baseline"]
            x4_ref = te["x4_full_seed_means_descriptive"]
            b_ood = x4_ref[b_name]["ood_rmse"]
            lin_ood = x4_ref["cp_sumlinbn"]["ood_rmse"]
            lt_b = best_x6 < b_ood
            lt_l = best_x6 < lin_ood
            k_b_cnt += int(lt_b)
            k_lin_cnt += int(lt_l)
            b_cell = f"{fmt_sig(b_ood)} (`{b_name}`)"
            lin_cell = fmt_sig(lin_ood)
            lt_b_en = "Yes" if lt_b else "No"
            lt_l_en = "Yes" if lt_l else "No"
        else:
            b_cell = lin_cell = lt_b_en = lt_l_en = "–"
        app_x6_rows_en.append([
            f"`{tk}`",
            f"{fmt_sig(lr['cp_max']['ood_rmse'])} ({fmt_sig(lr['cp_max']['id_rmse'], 3)})",
            f"{fmt_sig(lr['cp_pma']['ood_rmse'])} ({fmt_sig(lr['cp_pma']['id_rmse'], 3)})",
            f"{fmt_sig(lr['cp_multiagg']['ood_rmse'])} ({fmt_sig(lr['cp_multiagg']['id_rmse'], 3)})",
            b_cell, lin_cell, lt_b_en, lt_l_en,
        ])

    # Appendix Table E.1: CheMeleon Gate 3 + X7 Frozen Probe ID R2
    x7_tasks = x8a["verdict"]["X7"]["tasks"]
    app_g3_rows = []
    for tk in ["10k_hof", "10k_mr", "10k_logp", "qm9_alpha", "qm9_cv", "qm9_zpve"]:
        c = g3["criteria"][tk]
        p = x7_tasks[tk]
        add_ood = g3_means[(tk, "addbn")]
        app_g3_rows.append([
            f"`{tk}`",
            f"{fmt_sig(c['B'])} (`{c['best']}`)",
            fmt_sig(c["sumlinbn"]),
            fmt_pct(c["I"]),
            f"**{fmt_sig(add_ood)}**",
            fmt_pct(c["I_addbn"]),
            fmt_fixed(p["mean_id_r2"], 4),
            f"**{fmt_fixed(p['sum_id_r2'], 4)}**",
            fmt_sig(p["d_env"], 3),
        ])

    # Appendix Table F.1: X5-Qp Selected Heavy-Atom Bin Trajectory
    qp_bins_show = ["12", "15", "19", "25", "30", "35", "36"]
    app_x5_bins_rows = []
    rt_qp = x8b["verdict"]["X5"]["routes"]["X5-Qp"]
    for prop in ["alpha", "cv", "zpve"]:
        tk = f"qm9_{prop}@qm40qp"
        rds = rt_qp["tasks"][tk]["readouts"]
        for rd_key, rd_lbl in [("cp_sum", "`sum→MLP` (`B`)"), ("cp_sumlinbn", "`sum→BN→linear`"), ("cp_addbn", "`add+BN`"), ("cp_mean", "`mean→MLP`")]:
            ms = rds[rd_key]["merged_size_rmse"]
            raw = rds[rd_key]["size_rmse"]
            app_x5_bins_rows.append(
                [f"`{prop}`", rd_lbl, fmt_sig(raw["10"], 3), fmt_sig(raw["11"], 3)]
                + [fmt_sig(ms[b], 3) for b in qp_bins_show]
            )

    md_main_en = "\n\n".join([
        "<!-- GENERATED BY scripts/make_icml_tables.py; DO NOT HAND-EDIT -->",
        "### Table 1: Size-Matched and Size-Extrapolation Composition Ablation (`E-C`, D-MPNN, 3 seeds)\n\n"
        + md_table(
            ["Task–Split", "`mean`", "`mean+n`", "`mean+(n,n_H)`", "`mean+c_elem`", "`mean+c`", "`sum`", "$R_n$", "$R_{n,H}$", "$R_{c,\\text{elem}}$", "$R_c$"],
            t1_rows_en,
        ),
        "### Table 2: Post-Summation Linearity vs. Conventional Sum Readouts (`X4`, Chemprop v2.2.4, 5 seeds; OOD RMSE with ID RMSE in parentheses)\n\n"
        + md_table(
            ["Task–Split", "`sum`", "`sum+BN`", "`sum→BN→linear`", "`add+BN`", "`B`", "Gain (Linear)", "Gain (Additive)"],
            t2_rows_en,
            ["---", "---:", "---:", "---:", "---:", ":---:", "---:", "---:"],
        ),
        "### Table 3: Equal-Budget Hyperparameter Tuning (`Gate 2`, 8 configs/readout selected by validation RMSE, 5 seeds)\n\n"
        + md_table(
            ["Task", "`sum`", "`sum+BN`", "`sum→BN→linear`", "`add+BN`", "Tuned `B`", "Gain (Linear)", "Gain (Additive)"],
            t3_rows_en,
            ["---", "---:", "---:", "---:", "---:", ":---:", "---:", "---:"],
        ),
        "### Table 4: Post-Summation Linear GNN vs. Validation-Selected Atom-Environment Count Ridge Regression (`X3`, 13 primary splits)\n\n"
        + md_table(
            ["Task–Split", "Linear ID", "Ridge ID", "Linear OOD", "Ridge OOD", "`Ridge / Linear` (OOD)", "Unseen Env. %"],
            t4_rows_en,
        ),
        "### Table 5: Cross-Source (`X5-Qp`) and Same-Source (`X5-Ap`) Extrapolation to Larger Molecules in QM40 (up to 37 heavy atoms)\n\n"
        + md_table(
            ["Route", "Property", "$D$", "`B` OOD", "`sum→BN→linear`", "`add+BN`", "`mean`", "`ridge_env`", "vs. `B`", "OOD Slope (`lin`/`B`)", "Growth $g$ (`lin`/`B`)", "Gain $A$"],
            t5_rows_en,
            ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", ":---:", ":---:", "---:"],
        ),
        "### Table 6: Cross-Backbone Readout Transfer on BOOM Splits (`Gate 4` & `E-A`, 3 seeds)\n\n"
        + md_table(
            ["Backbone", "Property", "`mean→MLP` (`B`)", "`sum→MLP`", "`sum→BN→linear`", "Gain vs. `B`", "Seeds `< B`", "Atom-Masked `atomsum` → `atomsumbnlin` (`E-A`)"],
            t6a_rows,
            ["---", "---", "---:", "---:", "---:", "---:", ":---:", "---:"],
        ),
    ])

    md_app_en = "\n\n".join([
        "<!-- GENERATED BY scripts/make_icml_tables.py; DO NOT HAND-EDIT -->",
        "### Table C.1: Size-Homogeneous `mean→MLP` (`H1` / `cp_nmlp`) Qualification Check and OOD Comparison (`X4`)\n\n"
        + md_table(
            ["Task–Split", "`B`", "`B` ID", "`H1` ID", "`H1 / B` (ID)", "`OLS(n)` OOD", "`H1` OOD", "`sum→BN→linear` OOD", "`H1 / Linear` ($\\rho$)", "Qualified"],
            app_h1_rows_en,
            ["---", ":---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", ":---:"],
        ),
        "### Table D.1: Expressive and Learnable Pooling Controls (`X6`, default hyperparameters, 3 seeds vs. 5-seed `X4` references; OOD RMSE with ID RMSE in parentheses)\n\n"
        + md_table(
            ["Task–Split", "`max`", "4-Head `PMA`", "`multiagg`", "`X4` `B`", "`X4` `sum→BN→linear`", "Any `< B`", "Any `< Linear`"],
            app_x6_rows_en,
            ["---", "---:", "---:", "---:", "---:", "---:", ":---:", ":---:"],
        ),
        "### Table E.1: Pretrained CheMeleon Fine-Tuning (`Gate 3`, 3 seeds) and Frozen-Representation Linear Probe (`X7`, ID $R^2$)\n\n"
        + md_table(
            ["Task", "Standard `B` OOD", "`sum→BN→linear` OOD", "Gain (Linear)", "`add+BN` OOD", "Gain (Additive)", "Probe `mean` ID $R^2$", "Probe `sum` ID $R^2$", "$D_{\\text{env}}$"],
            app_g3_rows,
        ),
        "### Table F.1: `X5-Qp` (`QM9 → QM40`) OOD RMSE Trajectory Across Heavy-Atom Bins (`10*`, `11*` stranded descriptive bins; `12`–`36+` qualified bins)\n\n"
        + md_table(
            ["Prop.", "Readout", "`10*` ($n=5$)", "`11*` ($n=7$)", "`12` ($n=117$)", "`15` ($n=749$)", "`19+22` ($n=7317$)", "`25` ($n=11715$)", "`30` ($n=8060$)", "`35` ($n=15268$)", "`36+37` ($n=5063$)"],
            app_x5_bins_rows,
            ["---", "---"] + ["---:"] * 9,
        ),
    ])

    payload = {
        "schema": "ood-icml-tables-2026-11-25-v1",
        "source_sha256": rd.hashes,
        "zpve_review": {
            "observed_median_ratio": str(zpve_rev["observed_median_ratio"]),
            "composition_expected_ratio_E": str(zpve_rev["composition_expected_ratio_E"]),
            "observed_ratio_divided_by_E": str(zpve_rev["observed_ratio_divided_by_E"]),
        },
        "eb_summary": {
            "H_B1": eb_json["H_B1"],
            "H_B2": eb_json["H_B2"],
            "spearman_negD_A": str(eb_json["H_B2_detail"]["spearman_negD_A"]),
            "auc_A_ge_02": str(eb_json["H_B2_detail"]["auc_A_ge_02"]),
        },
        "summary_counts": {
            "X3_ridge_worse": f"{x8a['verdict']['X3']['counts']['ridge_worse']}/{x8a['verdict']['X3']['n']}",
            "X4_P_comp": f"{len(x8a['verdict']['X4']['P-comp']['met'])}/{x8a['verdict']['X4']['P-comp']['n']}",
            "X4_P_size": f"{len(x8a['verdict']['X4']['P-size']['met'])}/{x8a['verdict']['X4']['P-size']['n']}",
            "H1_qualified_qm9": f"{h1_qual['qm9_qualified_count']}/{h1_qual['qm9_total']}",
            "H1_qualified_10k": f"{h1_qual['tenk_qualified_count']}/{h1_qual['tenk_total']}",
            "X5_Qp_H_ED1": f"{len(x8b['verdict']['X5']['routes']['X5-Qp']['H-ED1']['met'])}/3",
            "X5_Qp_H_ED2": f"{len(x8b['verdict']['X5']['routes']['X5-Qp']['H-ED2']['met'])}/3",
            "X5_Qp_H_ED3": f"{len(x8b['verdict']['X5']['routes']['X5-Qp']['H-ED3']['met'])}/5",
            "X6_k_B": f"{k_b_cnt}/8",
            "X6_k_lin": f"{k_lin_cnt}/8",
        },
        "markdown": {
            "main_en": md_main_en,
            "appendix_en": md_app_en,
        },
    }
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    payload = build_all(ROOT)
    assert payload["summary_counts"]["X3_ridge_worse"] == "13/13"
    assert payload["summary_counts"]["X5_Qp_H_ED1"] == "3/3"
    assert payload["summary_counts"]["X5_Qp_H_ED2"] == "3/3"
    assert payload["summary_counts"]["X5_Qp_H_ED3"] == "5/5"
    assert payload["summary_counts"]["X6_k_B"] == "3/8"
    assert payload["summary_counts"]["X6_k_lin"] == "0/8"
    assert payload["summary_counts"]["H1_qualified_qm9"] == "1/9"

    if args.self_test and not args.build:
        print(json.dumps({"self_test": "passed", "summary_counts": payload["summary_counts"]}, indent=2))
        return

    if args.build:
        out_json = ROOT / "results_table_inputs" / "icml_tables_v1.json"
        out_main = ROOT / "icml" / "tables" / "icml_main_tables.md"
        out_app = ROOT / "icml" / "tables" / "icml_appendix_tables.md"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_main.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        out_main.write_text(payload["markdown"]["main_en"] + "\n", encoding="utf-8")
        out_app.write_text(payload["markdown"]["appendix_en"] + "\n", encoding="utf-8")
        print(json.dumps({"built": True, "summary_counts": payload["summary_counts"]}, indent=2))


if __name__ == "__main__":
    main()
