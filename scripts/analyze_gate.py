"""Evaluate PREREGISTRATION_gate.md. Written and hashed before the first gate run; it never selects on OOD.

    python -I scripts/analyze_gate.py status                       # counts finished runs only, prints no metric
    python -I scripts/analyze_gate.py gate1 --roots runs runs_plug runs_gate1
    python -I scripts/analyze_gate.py select2 --roots runs_gate2   # after the search: validation only -> selection.json
    python -I scripts/analyze_gate.py gate2 --roots runs_gate2     # runs_gate2/cfg<k>/<task>/cp_<v>/seed<s>/
    python -I scripts/analyze_gate.py gate3 --roots runs_gate3
    python -I scripts/analyze_gate.py gate4 --roots runs_gate4
    python -I scripts/analyze_gate.py decision --theory-confirmed no --asof 2026-12-04

Each gate writes results_gate/gate<N>.md and gate<N>.json. Cells are seed means of OOD RMSE (seed count in brackets).
I = (B - x) / B, where B is the baseline with the lowest mean OOD RMSE (the choice least favourable to the readout).
A failed run that produced NaN counts as a result; a missing run leaves the gate incomplete.
"""
import argparse
import datetime as dt
import glob
import json
import math
import os
import os.path as osp
import re

import numpy as np
import pandas as pd
from scipy import stats

DEADLINE = dt.date(2026, 12, 4)
DEV_VARIANTS = {"add", "addlr", "addsc", "addscbn", "sumlin"}  # development runs of P3, never analysed
QM9_BOOM = [f"qm9_{p}@boom" for p in ["mu", "alpha", "homo", "lumo", "gap", "r2", "zpve", "cv"]]
GATE1_TASKS = ["10k_density", "10k_hof"] + QM9_BOOM
GATE1_THRESHOLDS = {"10k_hof": (19.19, "EGNN"), "qm9_zpve@boom": (0.00170, "ModernBERT"),
                    "qm9_alpha@boom": (2.489, "ModernBERT"), "qm9_cv@boom": (0.593, "MLP")}
# BOOM Table 7 (arXiv:2505.01912), Chemprop OOD RMSE (report only: reproduction check of the mean readout)
BOOM_CHEMPROP = {"10k_hof": 99.72, "10k_density": 0.0347, "qm9_homo@boom": 0.0189, "qm9_lumo@boom": 0.0179, "qm9_gap@boom": 0.0269, "qm9_zpve@boom": 0.01277,
                 "qm9_r2@boom": 233.7, "qm9_alpha@boom": 4.850, "qm9_mu@boom": 2.304, "qm9_cv@boom": 2.118}
PRIMARY = ["10k_hof", "10k_mr", "10k_logp", "qm9_alpha", "qm9_cv", "qm9_zpve"]
GATE4_TASKS = ["qm9_alpha@boom", "qm9_cv@boom", "qm9_zpve@boom"]
SPEC = {  # readouts, baselines, treatment, seeds
    1: dict(readouts=["mean", "sum", "sumlinbn", "addbn"], seeds=range(5)),
    2: dict(readouts=["sum", "sumbn", "sumlinbn", "addbn"], base=["sum", "sumbn"], seeds=range(5), n_cfg=8),
    3: dict(readouts=["mean", "sum", "meanbn", "sumbn", "sumlinbn", "addbn"], base=["mean", "sum", "meanbn", "sumbn"],
            seeds=range(3)),
    4: dict(models=["g3d", "mbert"], readouts=["mean", "sum", "sumbnlin"], base=["mean", "sum"], seeds=range(3)),
}
PREFIX = {1: ("chemprop_", "cp_"), 2: ("chemprop_", "cp_"), 3: ("cm_",), 4: ("g3d_", "mbert_")}


def load(roots, gate):
    rows = []
    for root in roots:
        for p in glob.glob(osp.join(root, "**", "metrics.json"), recursive=True):
            m = json.load(open(p))
            name, task, seed = m["model"], m["task"], int(m["seed"])
            pre = next((x for x in PREFIX[gate] if name.startswith(x)), None)
            if pre is None:
                continue
            if gate == 4:
                model, readout = name.split("_", 1)
            else:
                model, readout = pre.rstrip("_"), name[len(pre):]
                if readout in DEV_VARIANTS:
                    continue
            cfg = re.search(r"(?:^|/)cfg(\d+)/", osp.relpath(p, root))
            rows.append(dict(task=task, model=model, readout=readout, seed=seed, cfg=int(cfg.group(1)) if cfg else 0,
                             ood=m.get("ood", {}).get("rmse", np.nan), id=m.get("id", {}).get("rmse", np.nan),
                             val=m.get("val", {}).get("rmse", np.nan)))
    d = pd.DataFrame(rows, columns=["task", "model", "readout", "seed", "cfg", "ood", "id", "val"])
    if gate != 4:
        d["model"] = "cp" if gate in (1, 2) else "cm"
    key = ["task", "model", "readout", "cfg", "seed"]
    # the same run seen through two roots is fine; different runs under one name are not
    spread = d.groupby(key).ood.agg(lambda x: x.max() / x.min() if (x > 0).all() else 1.0)
    assert (spread < 1.01).all(), f"different runs share a name:\n{spread[spread >= 1.01]}"
    return d.drop_duplicates(key, keep="last")


def seeds_of(d, task, readout, seeds, model=None, cfg=None, col="ood"):
    x = d[(d.task == task) & (d.readout == readout)]
    if model is not None:
        x = x[x.model == model]
    if cfg is not None:
        x = x[x.cfg == cfg]
    return x[x.seed.isin(list(seeds))].set_index("seed")[col].sort_index()


def seed_mean(x):
    return float(np.mean(np.asarray(x, float))) if len(x) else math.nan  # NaN propagates (pandas would skip it)


def pct(x):
    return "–" if math.isnan(x) else f"{100 * x:+.1f}%"


def fmt(x, n=None):
    s = "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4g}"
    return s if n is None else f"{s} ({n})"


def best_baseline(means, names):
    avail = {b: means[b] for b in names if not math.isnan(means[b])}
    if not avail:
        return None, math.nan
    b = min(avail, key=avail.get)
    return b, avail[b]


def compare(xb, xa, B):
    s = xb.index.intersection(xa.index)
    stable = bool(len(xa) and (xa < B).all())
    p = float(stats.ttest_rel(xb[s], xa[s]).pvalue) if len(s) >= 2 and not (np.isnan(xb[s]).any() or np.isnan(xa[s]).any()) else math.nan
    return stable, p


def write(out, gate, lines, summary):
    os.makedirs(out, exist_ok=True)
    with open(osp.join(out, f"gate{gate}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(osp.join(out, f"gate{gate}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("\n".join(lines))


def gate1(d, out):
    sp = SPEC[1]
    n_seed = len(sp["seeds"])
    L = ["# 闸门 1：在 BOOM 划分上复现（PREREGISTRATION_gate.md）\n",
         "官方 Chemprop v2.2.4，默认超参数，100 轮。单元格为 OOD RMSE 的种子均值（括号内为种子数）。\n",
         "| 任务 | mean | sum | sumlinbn | addbn | mean / BOOM Chemprop | 阈值（来自） | sumlinbn 低于阈值 |", "|---|---|---|---|---|---|---|---|"]
    res, complete = {}, True
    for t in GATE1_TASKS:
        cells, means = [], {}
        for r in sp["readouts"]:
            x = seeds_of(d, t, r, sp["seeds"])
            means[r] = seed_mean(x)
            cells.append(fmt(means[r], len(x)))
            complete &= len(x) == n_seed
        ratio = means["mean"] / BOOM_CHEMPROP[t] if t in BOOM_CHEMPROP else math.nan
        if t in GATE1_THRESHOLDS:
            thr, src = GATE1_THRESHOLDS[t]
            ok = bool(means["sumlinbn"] < thr)
            res[t] = dict(sumlinbn=means["sumlinbn"], threshold=thr, source=src, passed=ok)
            tail = f" {thr:g}（{src}） | {'是' if ok else '否'} |"
        else:
            tail = " – | – |"
        L.append(f"| {t} | " + " | ".join(cells) + f" | {fmt(ratio)} |" + tail)
    passed = complete and all(v["passed"] for v in res.values())
    L.append(f"\n**通过线：sumlinbn 在四个任务上同时低于阈值。{'结果不完整。' if not complete else ''}"
             f"判定：{'通过' if passed else ('未完成' if not complete else '未通过')}**\n")
    write(out, 1, L, dict(gate=1, complete=complete, passed=passed, criteria=res))


def select2(d):
    """Gate-2 selection from seed-0 validation RMSE only. Returns the selection and its table."""
    sp = SPEC[2]
    sel, L = {}, ["## 选中的配置\n", "| 任务 | 读出 | 选中 | 验证 RMSE（种子 0） | 已完成配置数 |", "|---|---|---|---|---|"]
    for t in PRIMARY:
        for r in sp["readouts"]:
            done = d[(d.task == t) & (d.readout == r) & (d.seed == 0)].set_index("cfg").val.sort_index()
            x = done.dropna()  # a diverged run counts as done but cannot be selected
            if len(x):
                k = int(x.idxmin())  # ties go to the lowest cfg (first minimum)
                sel[f"{t}|{r}"] = dict(cfg=k, val=float(x[k]), n_done=int(len(done)))
                L.append(f"| {t} | {r} | cfg{k} | {x[k]:.4g} | {len(done)}/{sp['n_cfg']} |")
            else:
                L.append(f"| {t} | {r} | – | – | {len(done)}/{sp['n_cfg']} |")
    return sel, L


def gate2(d, out):
    sp = SPEC[2]
    n_seed = len(sp["seeds"])
    sel, Ls = select2(d)
    L = ["# 闸门 2：所有读出用相同预算调参（PREREGISTRATION_gate.md）\n",
         "每个任务和读出在种子 0 上按验证 RMSE 选配置（8 组，cfg0 为 Chemprop 默认值），再用种子 0–4。选择不看 OOD。\n"] + Ls
    L += ["\n## 调参后的 OOD RMSE\n",
          "| 任务 | sum | sumbn | sumlinbn | addbn | B | sumlinbn 的 I | 逐种子都低于 B | 配对 p | addbn 的 I |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    res, complete = {}, True
    for t in PRIMARY:
        xs, means, cells = {}, {}, []
        for r in sp["readouts"]:
            s = sel.get(f"{t}|{r}")
            xs[r] = seeds_of(d, t, r, sp["seeds"], cfg=s["cfg"]) if s else pd.Series(dtype=float)
            means[r] = seed_mean(xs[r])
            complete &= s is not None and len(xs[r]) == n_seed and s["n_done"] == sp["n_cfg"]
            cells.append(fmt(means[r], len(xs[r])))
        b, B = best_baseline(means, sp["base"])
        I = (B - means["sumlinbn"]) / B if b else math.nan
        Ia = (B - means["addbn"]) / B if b else math.nan
        stable, p = compare(xs[b], xs["sumlinbn"], B) if b else (False, math.nan)
        res[t] = dict(B=B, best=b, sumlinbn=means["sumlinbn"], I=I, I_addbn=Ia, stable=stable, passed=bool(I >= 0.10))
        L.append(f"| {t} | " + " | ".join(cells) + f" | {b}: {fmt(B)} | {pct(I)} | {'是' if stable else '否'} | "
                 f"{fmt(p)} | {pct(Ia)} |")
    n_ok = sum(v["passed"] for v in res.values())
    passed = complete and n_ok >= 4
    L.append(f"\n**通过线：6 个任务中至少 4 个 I ≥ 10%。实际 {n_ok}/6。{'结果不完整。' if not complete else ''}"
             f"判定：{'通过' if passed else ('未完成' if not complete else '未通过')}**\n")
    write(out, 2, L, dict(gate=2, complete=complete, passed=passed, n_ok=n_ok, selection=sel, criteria=res))


def gate3(d, out):
    sp = SPEC[3]
    n_seed = len(sp["seeds"])
    L = ["# 闸门 3：预训练模型 CheMeleon（PREREGISTRATION_gate.md）\n",
         "CheMeleon 预训练权重，官方 Chemprop v2.2.4 微调 100 轮，种子 0–2。\n",
         "| 任务 | " + " | ".join(sp["readouts"]) + " | B | sumlinbn 的 I | 逐种子都低于 B | 配对 p | addbn 的 I |",
         "|---|" + "---|" * (len(sp["readouts"]) + 5)]
    res, complete = {}, True
    for t in PRIMARY:
        xs = {r: seeds_of(d, t, r, sp["seeds"]) for r in sp["readouts"]}
        means = {r: seed_mean(x) for r, x in xs.items()}
        complete &= all(len(x) == n_seed for x in xs.values())
        b, B = best_baseline(means, sp["base"])
        I = (B - means["sumlinbn"]) / B if b else math.nan
        Ia = (B - means["addbn"]) / B if b else math.nan
        stable, p = compare(xs[b], xs["sumlinbn"], B) if b else (False, math.nan)
        res[t] = dict(B=B, best=b, sumlinbn=means["sumlinbn"], I=I, I_addbn=Ia, stable=stable, passed=bool(I >= 0.10))
        L.append(f"| {t} | " + " | ".join(fmt(means[r], len(xs[r])) for r in sp["readouts"]) +
                 f" | {b}: {fmt(B)} | {pct(I)} | {'是' if stable else '否'} | {fmt(p)} | {pct(Ia)} |")
    n_ok = sum(v["passed"] for v in res.values())
    passed = complete and n_ok >= 4
    L.append(f"\n**通过线：6 个任务中至少 4 个 I ≥ 10%。实际 {n_ok}/6。{'结果不完整。' if not complete else ''}"
             f"判定：{'通过' if passed else ('未完成' if not complete else '未通过')}（不进入投稿去向的判定）**\n")
    write(out, 3, L, dict(gate=3, complete=complete, passed=passed, n_ok=n_ok, criteria=res))


def gate4(d, out):
    sp = SPEC[4]
    n_seed = len(sp["seeds"])
    L = ["# 闸门 4：其他架构上只换读出（PREREGISTRATION_gate.md）\n",
         "mean / sum：原 MLP 头；sumbnlin：求和 → BN → 线性。B 是前两种中较好者。种子 0–2。\n",
         "| 模型 | 任务 | mean | sum | sumbnlin | B | sumbnlin / B | ≤ 0.5 × B | 3/3 种子低于 B | 满足 |", "|---|---|---|---|---|---|---|---|---|---|"]
    res, complete = {}, True
    for m in sp["models"]:
        res[m] = {}
        for t in GATE4_TASKS:
            xs = {r: seeds_of(d, t, r, sp["seeds"], model=m) for r in sp["readouts"]}
            means = {r: seed_mean(x) for r, x in xs.items()}
            complete &= all(len(x) == n_seed for x in xs.values())
            b, B = best_baseline(means, sp["base"])
            x = xs["sumbnlin"]
            half = bool(b and means["sumbnlin"] <= 0.5 * B)
            every = bool(b and len(x) == n_seed and (x < B).all())
            res[m][t] = dict(B=B, best=b, sumbnlin=means["sumbnlin"], ratio=means["sumbnlin"] / B if b else math.nan,
                             half=half, every_seed=every, ok=half and every)
            L.append(f"| {m} | {t} | " + " | ".join(fmt(means[r], len(xs[r])) for r in sp["readouts"]) +
                     f" | {b}: {fmt(B)} | {fmt(res[m][t]['ratio'])} | {'是' if half else '否'} | {'是' if every else '否'} | "
                     f"{'是' if half and every else '否'} |")
    n_ok = {m: sum(v["ok"] for v in res[m].values()) for m in sp["models"]}
    passed = complete and any(n >= 2 for n in n_ok.values())
    L.append(f"\n**通过线：至少一个模型在 3 个任务中至少 2 个上满足两条。实际 {', '.join(f'{m} {n}/3' for m, n in n_ok.items())}。"
             f"{'结果不完整。' if not complete else ''}判定：{'通过' if passed else ('未完成' if not complete else '未通过')}**\n")
    write(out, 4, L, dict(gate=4, complete=complete, passed=passed, n_ok=n_ok, criteria=res))


def decision(out, theory, asof):
    late = asof > DEADLINE
    status = {}
    for g in (1, 2, 3, 4):
        p = osp.join(out, f"gate{g}.json")
        s = json.load(open(p)) if osp.exists(p) else dict(complete=False, passed=False)
        status[g] = "通过" if s["passed"] else ("未通过" if s["complete"] or late else "未完成")
    pending = any(status[g] == "未完成" for g in (1, 2, 4))
    icml = all(status[g] == "通过" for g in (1, 2, 4)) and theory
    verdict = "转投 ICML 2027" if icml else ("尚待闸门结果" if pending else "投 Journal of Cheminformatics")
    L = ["# 投稿去向（PREREGISTRATION_gate.md 的决策规则）\n", f"截至 {asof}（时限 {DEADLINE}，之后未完成的闸门按未通过处理）。\n",
         "| 闸门 | 状态 | 进入判定 |", "|---|---|---|"]
    L += [f"| {g} | {status[g]} | {'是' if g != 3 else '否（只报告）'} |" for g in (1, 2, 3, 4)]
    L.append(f"\n理论部分经作者审阅确认：{'是' if theory else '否'}\n\n**判定：{verdict}**\n")
    os.makedirs(out, exist_ok=True)
    with open(osp.join(out, "decision.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def status(roots_by_gate):
    for g, roots in roots_by_gate.items():
        n = sum(len(glob.glob(osp.join(r, "**", "metrics.json"), recursive=True)) for r in roots if osp.isdir(r))
        print(f"gate {g}: {n} metrics.json under {', '.join(roots)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["gate1", "gate2", "gate3", "gate4", "decision", "status", "select2"])
    ap.add_argument("--roots", nargs="*", default=[])
    ap.add_argument("--out", default="results_gate")
    ap.add_argument("--theory-confirmed", choices=["yes", "no"], default="no")
    ap.add_argument("--asof", type=dt.date.fromisoformat, default=dt.date.today())
    a = ap.parse_args()
    if a.what == "status":
        status({1: ["runs_gate1"], 2: ["runs_gate2"], 3: ["runs_gate3"], 4: ["runs_gate4"]})
    elif a.what == "select2":  # between the search and the final runs of gate 2; reads and prints validation RMSE only
        sel, L = select2(load(a.roots, 2))
        print("\n".join(L))
        n_cfg = SPEC[2]["n_cfg"]
        missing = [k for k, v in sel.items() if v["n_done"] < n_cfg] + [f"{t}|{r}" for t in PRIMARY for r in SPEC[2]["readouts"]
                                                                       if f"{t}|{r}" not in sel]
        if missing:
            raise SystemExit(f"search incomplete for {missing}; selection not written")
        with open(osp.join(a.roots[0], "selection.json"), "w") as f:
            json.dump(sel, f, indent=1)
    elif a.what == "decision":
        decision(a.out, a.theory_confirmed == "yes", a.asof)
    else:
        g = int(a.what[-1])
        {1: gate1, 2: gate2, 3: gate3, 4: gate4}[g](load(a.roots, g), a.out)


if __name__ == "__main__":
    main()
