"""Accuracy metrics plus diagnostics for the 'predictions collapse into the training label range' claim."""
import numpy as np


def basic(y, p):
    err = p - y
    ss = np.sum((y - y.mean()) ** 2)
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - np.sum(err ** 2) / ss) if ss > 0 else float("nan"),
        "n": int(len(y)),
    }


def compression(y_train, y_ood, p_ood):
    """How far OOD predictions leave the training label range, per tail.

    slope         : OLS slope of prediction on truth over the OOD set (1 = no compression)
    frac_beyond   : fraction of tail molecules predicted beyond the train range on the correct side
    reach         : sum(pred - train_edge) / sum(true - train_edge) over tail molecules whose label is
                    outside the train range (ratio of sums for stability); 0 = clipped at the
                    training edge, 1 = perfect extrapolation, <0 = pulled back inside the range
    """
    lo, hi = float(np.min(y_train)), float(np.max(y_train))
    med = float(np.median(y_train))
    out = {"train_min": lo, "train_max": hi}
    if len(y_ood) > 1 and np.std(y_ood) > 0:
        out["slope"] = float(np.polyfit(y_ood, p_ood, 1)[0])
    for name, m, edge, sign in (("high", y_ood > med, hi, 1.0), ("low", y_ood <= med, lo, -1.0)):
        if m.sum() == 0:
            continue
        y, p = y_ood[m], p_ood[m]
        out[f"{name}_n"] = int(m.sum())
        out[f"{name}_rmse"] = float(np.sqrt(np.mean((p - y) ** 2)))
        out[f"{name}_frac_beyond"] = float(np.mean(sign * (p - edge) > 0))
        beyond = sign * (y - edge) > 1e-8  # only molecules truly outside the train range
        if beyond.any():
            out[f"{name}_reach"] = float(np.sum(p[beyond] - edge) / np.sum(y[beyond] - edge))
    return out


def evaluate(y, pred, split):
    res = {}
    for s in ("train", "val", "id", "ood"):
        m = split == s
        if m.any():
            res[s] = basic(y[m], pred[m])
    tr, ood = split == "train", split == "ood"
    if ood.any() and tr.any():
        res["ood_compression"] = compression(y[tr], y[ood], pred[ood])
    return res
