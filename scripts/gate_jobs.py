"""Job lists for PREREGISTRATION_gate.md, one run per line: GATE TASK VARIANT SEED CFG (longest runs first).

    python scripts/gate_jobs.py g1 | g2search | g2final | g3 | g4
g2final needs runs_gate2/selection.json (analyze_gate.py select2) and the cfg0 import (gate2_cfg0.sh).
"""
import json
import os.path as osp
import sys

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
QM9_BOOM = [f"qm9_{p}@boom" for p in ["alpha", "cv", "zpve", "mu", "homo", "lumo", "gap", "r2"]]
PRIMARY = ["qm9_alpha", "qm9_cv", "qm9_zpve", "10k_hof", "10k_mr", "10k_logp"]
G2 = ["sum", "sumbn", "sumlinbn", "addbn"]


def g1():
    for t in QM9_BOOM:
        for v in ["mean", "sum", "sumlinbn", "addbn"]:
            for s in range(5):
                yield 1, t, v, s, 0
    # 10k_hof is complete (runs/ and runs_plug/); 10k_density reuses runs/10k_density/chemprop_{mean,sum}/seed0-2
    for v in ["mean", "sum", "sumlinbn", "addbn"]:
        for s in range(5):
            if not (v in ("mean", "sum") and s <= 2):
                yield 1, "10k_density", v, s, 0


def g2search():
    for k in range(1, 8):
        for t in PRIMARY:
            for v in G2:
                yield 2, t, v, 0, k


def g2final():
    sel = json.load(open(osp.join(ROOT, "runs_gate2", "selection.json")))
    for t in PRIMARY:
        for v in G2:
            k = sel[f"{t}|{v}"]["cfg"]
            for s in range(5):
                if osp.exists(osp.join(ROOT, "runs_gate2", f"cfg{k}", t, f"cp_{v}", f"seed{s}", "metrics.json")):
                    continue
                old = ("runs", f"chemprop_{v}") if v == "sum" and s <= 2 else ("runs_plug", f"cp_{v}")
                if k == 0 and osp.exists(osp.join(ROOT, old[0], t, old[1], f"seed{s}", "metrics.json")):
                    print(f"cfg0 run exists but was not imported: {t} {v} seed{s} (run gate2_cfg0.sh)", file=sys.stderr)
                    continue
                yield 2, t, v, s, k


def g3():
    for t in PRIMARY:
        for v in ["mean", "sum", "meanbn", "sumbn", "sumlinbn", "addbn"]:
            for s in range(3):
                yield 3, t, v, s, 0


def g4():
    for m in ["g3d", "mbert"]:
        for t in ["qm9_alpha@boom", "qm9_cv@boom", "qm9_zpve@boom"]:
            for r in ["mean", "sum", "sumbnlin"]:
                for s in range(3):
                    yield 4, t, f"{m}_{r}", s, 0


if __name__ == "__main__":
    for job in dict(g1=g1, g2search=g2search, g2final=g2final, g3=g3, g4=g4)[sys.argv[1]]():
        print(*job)
