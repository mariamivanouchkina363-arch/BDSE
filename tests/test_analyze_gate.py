"""Synthetic checks for scripts/analyze_gate.py (no real data is touched).

    python -m pytest tests/test_analyze_gate.py -q
"""
import json
import math
import os
import os.path as osp
import subprocess
import sys

SCRIPT = osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), "scripts", "analyze_gate.py")
QM9_BOOM = [f"qm9_{p}@boom" for p in ["mu", "alpha", "homo", "lumo", "gap", "r2", "zpve", "cv"]]
PRIMARY = ["10k_hof", "10k_mr", "10k_logp", "qm9_alpha", "qm9_cv", "qm9_zpve"]


def run(root, task, model, seed, ood, val=1.0, sub=""):
    path = osp.join(root, sub, task, model, f"seed{seed}")
    os.makedirs(path, exist_ok=True)
    with open(osp.join(path, "metrics.json"), "w") as f:
        json.dump(dict(task=task, model=model, seed=seed, ood=dict(rmse=ood), id=dict(rmse=0.1), val=dict(rmse=val)), f)


def analyze(what, roots, out, *extra):
    r = subprocess.run([sys.executable, SCRIPT, what, "--roots", *map(str, roots), "--out", str(out), *extra],
                       capture_output=True, text=True)
    summary = osp.join(out, f"{what}.json")
    return r, (json.load(open(summary)) if r.returncode == 0 and osp.exists(summary) else None)


def gate1_runs(root, sumlinbn, seeds=range(5)):
    for t in ["10k_density", "10k_hof"] + QM9_BOOM:
        for s in seeds:
            for v, x in dict(mean=10.0, sum=5.0, addbn=4.0).items():
                run(root, t, f"cp_{v}", s, x)
            run(root, t, "cp_sumlinbn", s, sumlinbn.get(t, 3.0))


GOOD1 = {"10k_hof": 18.0, "qm9_zpve@boom": 0.001, "qm9_alpha@boom": 2.0, "qm9_cv@boom": 0.5}


def test_gate1_passes_only_when_all_four_thresholds_are_met(tmp_path):
    gate1_runs(tmp_path / "a", GOOD1)
    _, s = analyze("gate1", [tmp_path / "a"], tmp_path / "o")
    assert s["complete"] and s["passed"]
    gate1_runs(tmp_path / "b", {**GOOD1, "qm9_cv@boom": 0.593})  # equal to the threshold is not below it
    _, s = analyze("gate1", [tmp_path / "b"], tmp_path / "o2")
    assert s["complete"] and not s["passed"] and not s["criteria"]["qm9_cv@boom"]["passed"]


def test_gate1_missing_seed_is_incomplete_and_dev_runs_are_ignored(tmp_path):
    gate1_runs(tmp_path / "a", GOOD1, seeds=range(4))
    run(tmp_path / "a", "10k_hof", "cp_sumlin", 4, 1.0)  # development variant: never analysed
    _, s = analyze("gate1", [tmp_path / "a"], tmp_path / "o")
    assert not s["complete"] and not s["passed"]


def test_conflicting_runs_under_one_name_stop_the_analysis(tmp_path):
    gate1_runs(tmp_path / "a", GOOD1)
    run(tmp_path / "b", "10k_hof", "chemprop_mean", 0, 99.0)  # same task, readout and seed as cp_mean, different value
    r, _ = analyze("gate1", [tmp_path / "a", tmp_path / "b"], tmp_path / "o")
    assert r.returncode != 0 and "different runs share a name" in r.stderr


def gate2_runs(root, n_good_tasks):
    for i, t in enumerate(PRIMARY):
        for k in range(8):
            for v in ["sum", "sumbn", "sumlinbn", "addbn"]:
                # cfg3 has the lowest validation error, cfg5 the lowest OOD error: selection must pick cfg3
                val = 0.5 if k == 3 else 1.0 + k
                ood = {"sum": 10.0, "sumbn": 9.0, "sumlinbn": 7.0 if i < n_good_tasks else 8.5, "addbn": 7.0}[v]
                if k == 5:
                    ood = 0.01
                for s in range(5 if k == 3 else 1):
                    run(root, t, f"cp_{v}", s, ood, val=val, sub=f"cfg{k}")


def test_gate2_selects_on_validation_and_counts_tasks(tmp_path):
    gate2_runs(tmp_path / "a", n_good_tasks=4)
    _, s = analyze("gate2", [tmp_path / "a"], tmp_path / "o")
    assert all(v["cfg"] == 3 for v in s["selection"].values())
    assert s["complete"] and s["passed"] and s["n_ok"] == 4  # (9 - 7) / 9 = 22% on four tasks, (9 - 8.5) / 9 on two
    gate2_runs(tmp_path / "b", n_good_tasks=3)
    _, s = analyze("gate2", [tmp_path / "b"], tmp_path / "o2")
    assert s["complete"] and not s["passed"] and s["n_ok"] == 3


def test_gate3_baseline_is_the_best_of_four(tmp_path):
    for t in PRIMARY:
        for s in range(3):
            for v, x in dict(mean=10.0, sum=5.0, meanbn=11.0, sumbn=4.0, sumlinbn=3.5, addbn=3.0).items():
                run(tmp_path / "a", t, f"cm_{v}", s, x)
    _, s = analyze("gate3", [tmp_path / "a"], tmp_path / "o")
    assert s["complete"] and s["passed"]
    assert all(v["best"] == "sumbn" and abs(v["I"] - 0.125) < 1e-9 for v in s["criteria"].values())


def gate4_runs(root, g3d, nan_seed=False):
    for m in ["g3d", "mbert"]:
        for t in ["qm9_alpha@boom", "qm9_cv@boom", "qm9_zpve@boom"]:
            for s in range(3):
                run(root, t, f"{m}_mean", s, 10.0)
                run(root, t, f"{m}_sum", s, 8.0)
                x = g3d[t][s] if m == "g3d" else 7.0
                run(root, t, f"{m}_sumbnlin", s, float("nan") if (nan_seed and m == "g3d" and s == 0) else x)


def test_gate4_needs_half_of_b_and_every_seed_below_b(tmp_path):
    good = {"qm9_alpha@boom": [3.0, 4.0, 5.0], "qm9_cv@boom": [3.0, 4.0, 4.5], "qm9_zpve@boom": [9.0, 9.0, 9.0]}
    gate4_runs(tmp_path / "a", good)
    _, s = analyze("gate4", [tmp_path / "a"], tmp_path / "o")
    assert s["complete"] and s["passed"] and s["n_ok"] == {"g3d": 2, "mbert": 0}
    # mean 3.0 <= 4.0 but one seed (8.5) is not below B = 8.0
    bad = {**good, "qm9_cv@boom": [0.25, 0.25, 8.5]}
    gate4_runs(tmp_path / "b", bad)
    _, s = analyze("gate4", [tmp_path / "b"], tmp_path / "o2")
    assert s["complete"] and not s["passed"] and s["n_ok"]["g3d"] == 1


def test_gate4_diverged_run_counts_as_a_failure_not_a_gap(tmp_path):
    good = {"qm9_alpha@boom": [3.0, 4.0, 5.0], "qm9_cv@boom": [3.0, 4.0, 4.5], "qm9_zpve@boom": [3.0, 3.0, 3.0]}
    gate4_runs(tmp_path / "a", good, nan_seed=True)
    _, s = analyze("gate4", [tmp_path / "a"], tmp_path / "o")
    assert s["complete"] and not s["passed"]
    assert all(math.isnan(v["sumbnlin"]) for v in s["criteria"]["g3d"].values())


def test_decision_rule_and_deadline(tmp_path):
    out = tmp_path / "o"
    os.makedirs(out)
    for g, passed in {1: True, 2: True, 4: True}.items():
        json.dump(dict(complete=True, passed=passed), open(out / f"gate{g}.json", "w"))
    r = subprocess.run([sys.executable, SCRIPT, "decision", "--out", str(out), "--theory-confirmed", "no", "--asof", "2026-11-20"],
                       capture_output=True, text=True)
    assert "投 Journal of Cheminformatics" in r.stdout  # theory not confirmed
    r = subprocess.run([sys.executable, SCRIPT, "decision", "--out", str(out), "--theory-confirmed", "yes", "--asof", "2026-11-20"],
                       capture_output=True, text=True)
    assert "转投 ICML 2027" in r.stdout
    json.dump(dict(complete=False, passed=False), open(out / "gate4.json", "w"))
    r = subprocess.run([sys.executable, SCRIPT, "decision", "--out", str(out), "--theory-confirmed", "yes", "--asof", "2026-11-20"],
                       capture_output=True, text=True)
    assert "尚待闸门结果" in r.stdout
    r = subprocess.run([sys.executable, SCRIPT, "decision", "--out", str(out), "--theory-confirmed", "yes", "--asof", "2026-12-05"],
                       capture_output=True, text=True)
    assert "投 Journal of Cheminformatics" in r.stdout
