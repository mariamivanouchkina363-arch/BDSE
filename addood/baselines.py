"""Non-GNN baselines.

ridge_<scheme> : linear group additivity, RidgeCV on fragment counts (the "dumb baseline").
rf_ecfp        : random forest on ECFP4 counts (BOOM's RF used RDKit descriptors).
blt_ecfp       : bilinear transduction (Netanyahu et al. 2023; Segal et al. 2025, refs_code/matex),
                 y(x) = <f(x - a), g(a)> with anchor a chosen from train so that the test delta
                 x - a is close to deltas seen in training. Simplified re-implementation.
"""
import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GridSearchCV

from .fragments import fragment_counts


def ecfp_counts(smiles, radius=2, n_bits=2048):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return np.stack([gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles]).astype(np.float32)


def run_ridge(smiles, y, split, scheme):
    counts = fragment_counts(smiles, scheme)
    tr = split == "train"
    vec = DictVectorizer(sparse=True)
    X_tr = vec.fit_transform([c for c, t in zip(counts, tr) if t])  # unseen fragments get weight 0
    X = vec.transform(counts)
    alphas = np.logspace(-3, 3, 13)
    # RidgeCV's default LOO-GCV eigendecomposes a dense p x p Gram matrix; for QM9-scale
    # vocabularies (brics ~70k, env2 ~180k fragments) that needs 39-265 GB of RAM and gets
    # OOM-killed. Fall back to explicit 5-fold CV (same estimator, same alpha grid, sparse
    # solvers) when the vocabulary is too large. 10k tasks and env1 keep the exact GCV path.
    if X_tr.shape[1] <= 20000:
        model = RidgeCV(alphas=alphas).fit(X_tr, y[tr])
        alpha_sel = "gcv"
    else:
        # same estimator / alpha grid / 5-fold CV that RidgeCV(cv=5) runs internally, but with
        # the lsqr solver: sparse_cg needs ~25 min per qm9 env2 job (181k features) while lsqr
        # solves the identical ridge objective in ~9 min.
        model = GridSearchCV(Ridge(solver="lsqr"), {"alpha": alphas}, cv=5).fit(X_tr, y[tr])
        alpha_sel = "cv5"
    alpha = float(getattr(model, "alpha_", None) or model.best_estimator_.alpha)
    return model.predict(X), {"alpha": alpha, "n_frag": len(vec.vocabulary_),
                              "alpha_sel": alpha_sel}


def run_rf(smiles, y, split, seed, n_estimators=500):
    X = ecfp_counts(smiles)
    tr = split == "train"
    model = RandomForestRegressor(n_estimators=n_estimators, max_features="sqrt", n_jobs=-1,
                                  random_state=seed).fit(X[tr], y[tr])
    return model.predict(X), {}


class _BLT(nn.Module):
    def __init__(self, d_in, hidden=512, k=64):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, k))
        self.g = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, k))

    def forward(self, x, a):
        return (self.f(x - a) * self.g(a)).sum(-1)


def run_blt(smiles, y, split, seed, device, epochs=200, batch_size=256, lr=1e-3,
            n_bank=4096, n_cand=256, top_k=5):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = torch.from_numpy(np.log1p(ecfp_counts(smiles))).to(device)
    tr = np.where(split == "train")[0]
    mu, sd = y[tr].mean(), y[tr].std()
    Y = torch.from_numpy(((y - mu) / sd).astype(np.float32)).to(device)
    model = _BLT(X.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    tr_t = torch.from_numpy(tr).to(device)
    steps = max(1, len(tr) // batch_size)
    for _ in range(epochs):
        for _ in range(steps):
            i = tr_t[torch.randint(len(tr), (batch_size,), device=device)]
            j = tr_t[torch.randint(len(tr), (batch_size,), device=device)]
            loss = ((model(X[i], X[j]) - Y[i]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    bank = X[tr[rng.integers(len(tr), size=n_bank)]] - X[tr[rng.integers(len(tr), size=n_bank)]]
    preds = np.empty(len(y), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(y), 64):
            xb = X[start:start + 64]
            cand = X[tr[rng.integers(len(tr), size=n_cand)]]
            deltas = xb[:, None, :] - cand[None, :, :]              # [B, C, D]
            dist = torch.cdist(deltas.reshape(-1, X.shape[1]), bank).min(-1).values.view(len(xb), n_cand)
            idx = dist.topk(top_k, largest=False).indices          # anchors whose delta looks familiar
            a = cand[idx]                                          # [B, k, D]
            p = model(xb[:, None, :].expand_as(a), a).mean(-1)
            preds[start:start + len(xb)] = p.cpu().numpy()
    return preds * sd + mu, {}
