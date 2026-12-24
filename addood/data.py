"""Task construction: BOOM property-space OOD splits plus exactly-additive synthetic controls.

Every task is materialised once as data/splits/<task>.csv with columns smiles,y,split where
split is one of train / val / id / ood. `val` is a fixed 10% of BOOM's train split used only for
early stopping; nothing ever selects on `ood`.

The split rule follows BOOM (Antoniuk et al., NeurIPS 2025; refs_code/BOOM/boom/data):
fit a 1-D Gaussian KDE (Scott bandwidth) on the labels, send the N lowest-density molecules
to OOD, and send ~5% of the rest to the ID test set.
"""
import os
import os.path as osp
import random
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.neighbors import KernelDensity

ROOT = osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), "data")
RAW = osp.join(ROOT, "raw")
SPLITS = osp.join(ROOT, "splits")

URL_10K = "https://raw.githubusercontent.com/FLASK-LLNL/LLNL-10k-Dataset/refs/heads/main/{}"
URL_QM9_XYZ = "https://springernature.figshare.com/ndownloader/files/3195389"
URL_QM9_DEEPCHEM = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/qm9.csv"

QM9_PROPS = ["mu", "alpha", "homo", "lumo", "gap", "r2", "zpve", "cv"]
TASKS = (
    ["10k_density", "10k_hof"]
    + [f"qm9_{p}" for p in QM9_PROPS]
    # synthetic controls: Crippen logP / MR are exact sums of atom-type contributions
    + ["10k_logp", "10k_mr", "qm9_logp", "10k_logp_nl"]
)
# fragment-combination holdout variants (see combo_split); built on demand
COMBO_TASKS = [f"{t}@combo" for t in ["10k_mr", "10k_logp", "10k_hof", "qm9_cv", "qm9_alpha", "qm9_zpve"]]
# extensive (size-additive) vs intensive labels; used only to pick sensible defaults/plots
INTENSIVE = {"10k_density", "qm9_homo", "qm9_lumo", "qm9_gap", "qm9_mu"}


def _download(url, path):
    if osp.exists(path):
        return path
    os.makedirs(osp.dirname(path), exist_ok=True)
    print(f"downloading {url} -> {path}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as r, open(path + ".part", "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.replace(path + ".part", path)
    return path


def kde_ood_mask(y, n_ood):
    kde = KernelDensity(kernel="gaussian", bandwidth="scott").fit(y.reshape(-1, 1))
    dens = np.exp(kde.score_samples(y.reshape(-1, 1)))
    mask = np.zeros(len(y), dtype=bool)
    mask[np.argpartition(dens, n_ood)[:n_ood]] = True
    return mask


def _assign(ood_mask, rng_draw):
    """BOOM's rule: non-OOD rows go to ID test with prob 0.05 (one draw per non-OOD row, in order)."""
    split = np.empty(len(ood_mask), dtype=object)
    for i, o in enumerate(ood_mask):
        split[i] = "ood" if o else ("id" if rng_draw() < 0.05 else "train")
    return split


def _carve_val(split, frac=0.1, seed=0):
    rng = np.random.default_rng(seed)
    tr = np.where(split == "train")[0]
    val = rng.choice(tr, size=int(round(frac * len(tr))), replace=False)
    split = split.copy()
    split[val] = "val"
    return split


# ----------------------------------------------------------------------------- raw tables

def load_10k():
    dens = pd.read_csv(_download(URL_10K.format("10k_dft_density_data.csv"),
                                 osp.join(RAW, "10k_dft_density_data.csv")))
    hof = pd.read_csv(_download(URL_10K.format("10k_dft_hof_data.csv"),
                                osp.join(RAW, "10k_dft_hof_data.csv")))
    assert (dens.iloc[:, 0] == hof.iloc[:, 0]).all()
    df = pd.DataFrame({"smiles": dens.iloc[:, 0], "density": dens.iloc[:, 1], "hof": hof.iloc[:, 1]})
    # BOOM keys a dict by SMILES, so the first occurrence position wins and the last value wins
    last = df.groupby("smiles", sort=False).last()
    return last.reset_index()


def _parse_qm9_xyz(tar_path):
    rows = []
    with tarfile.open(tar_path, "r") as tar:
        for member in tar.getmembers():
            lines = [l.decode() for l in tar.extractfile(member).readlines()]
            n = int(lines[0])
            props = lines[1].split()
            vals = [float(v) for v in props[2:]]
            names = ["A", "B", "C", "mu", "alpha", "homo", "lumo", "gap", "r2", "zpve",
                     "u0", "u298", "h298", "g298", "cv"]
            rec = dict(zip(names, vals))
            rec["smiles"] = lines[n + 3].split("\t")[0].strip()
            rec["idx"] = int(props[1])
            rows.append(rec)
    return pd.DataFrame(rows).sort_values("idx").reset_index(drop=True)


def load_qm9():
    """QM9 with BOOM's SMILES (figshare xyz, first SMILES column) when reachable, else DeepChem's CSV."""
    cache = osp.join(RAW, "qm9_table.csv")
    if osp.exists(cache):
        return pd.read_csv(cache)
    xyz = osp.join(RAW, "dsgdb9nsd.xyz.tar.bz2")
    try:
        df = _parse_qm9_xyz(_download(URL_QM9_XYZ, xyz))
        df["source"] = "figshare"
    except Exception as e:  # figshare often serves a JS challenge to scripts
        print(f"figshare QM9 unavailable ({e}); falling back to DeepChem qm9.csv")
        if osp.exists(xyz) and osp.getsize(xyz) < 1_000_000:
            os.remove(xyz)
        dc = pd.read_csv(_download(URL_QM9_DEEPCHEM, osp.join(RAW, "qm9_deepchem.csv")))
        df = dc.rename(columns=str.lower)[["smiles"] + QM9_PROPS].copy()
        df["source"] = "deepchem"
    df = df.drop_duplicates("smiles", keep="first").reset_index(drop=True)
    df.to_csv(cache, index=False)
    return df


# ----------------------------------------------------------------------------- tasks

def _crippen(smiles, which):
    from rdkit import Chem
    from rdkit.Chem import Crippen
    f = Crippen.MolLogP if which == "logp" else Crippen.MolMR
    return np.array([f(Chem.MolFromSmiles(s)) for s in smiles])


def _nonadditive_logp(smiles):
    """logP plus a bounded, explicitly non-additive interaction term (tests the epsilon branch)."""
    from rdkit import Chem
    from rdkit.Chem import Crippen, rdMolDescriptors
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        rings = rdMolDescriptors.CalcNumAromaticRings(m)
        hbd = rdMolDescriptors.CalcNumHBD(m)
        out.append(Crippen.MolLogP(m) + np.sin(rings * hbd))
    return np.array(out)


def combo_split(smiles, seed=0, target_frac=0.15, min_count=5, max_frac=0.01):
    """Fragment-combination holdout ("<task>@combo").

    Randomly holds out radius-2 atom environments (each present in between `min_count` molecules
    and `max_frac` of the dataset) until ~`target_frac` of molecules contain at least one of them;
    those molecules form the OOD set. Their radius-1 environments are almost always still seen in
    training, so OOD molecules are new *combinations* of known local parts: exactly the regime in
    which fragment-local contributions (add_env1) should beat context-dependent ones (add_none).
    """
    from collections import defaultdict

    from rdkit import Chem

    from .fragments import fragment_keys

    occ = defaultdict(list)
    for i, s in enumerate(smiles):
        for k in {k for k in fragment_keys(Chem.MolFromSmiles(s), "env2") if k.startswith("r2:")}:
            occ[k].append(i)
    n = len(smiles)
    cands = sorted(k for k, v in occ.items() if min_count <= len(v) <= max_frac * n)
    rng = np.random.default_rng(seed)
    rng.shuffle(cands)
    held = np.zeros(n, dtype=bool)
    for k in cands:
        if held.mean() >= target_frac:
            break
        held[occ[k]] = True
    split = np.where(held, "ood", "train").astype(object)
    rest = np.where(~held)[0]
    split[rng.choice(rest, size=int(round(0.05 * len(rest))), replace=False)] = "id"
    return _carve_val(split)


ALKYL_END_GROUPS = ["", "O", "N", "Cl", "Br", "F", "S", "OC", "SC", "C#N", "C(=O)O", "C(=O)N", "C(=O)OC",
                    "OC(=O)C", "NC(=O)C", "C(F)(F)F", "c1ccccc1", "[N+](=O)[O-]"]


def alkane_task(max_train_len=10, max_len=30, seed=0):
    """Homologous series C_n + end group; label = Crippen MR (exactly additive in atom types).
    train/val/id use chain length <= max_train_len, ood uses strictly longer chains (pure size extrapolation)."""
    smiles = [("C" * n) + g for g in ALKYL_END_GROUPS for n in range(1, max_len + 1)]
    n_c = np.array([n for _ in ALKYL_END_GROUPS for n in range(1, max_len + 1)])
    y = _crippen(smiles, "mr")
    rng = np.random.default_rng(seed)
    split = np.where(n_c > max_train_len, "ood", "train").astype(object)
    tr = np.where(split == "train")[0]
    split[rng.choice(tr, size=int(round(0.1 * len(tr))), replace=False)] = "id"
    return pd.DataFrame({"smiles": smiles, "y": y, "split": _carve_val(split)})


SIZE_TASKS = ["10k_hof", "10k_mr", "10k_logp", "10k_density", "qm9_alpha", "qm9_cv", "qm9_zpve"]
SIZE_SPLIT_TASKS = [f"{t}@{k}" for t in SIZE_TASKS for k in ("sizematch", "sizeood")]


def n_heavy(smiles):
    from rdkit import Chem
    return np.array([Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smiles])


def _size_strata(n, min_size=300):
    """Group consecutive heavy-atom counts into strata of >= min_size molecules (last small one merged)."""
    ids, cur, acc = {}, 0, 0
    for v in np.unique(n):
        ids[v] = cur
        acc += int((n == v).sum())
        if acc >= min_size:
            cur, acc = cur + 1, 0
    strat = np.array([ids[v] for v in n])
    if acc and cur > 0:  # leftover stratum too small: merge into the previous one
        strat[strat == cur] = cur - 1
    return strat


def sizematch_split(smiles, y, ood_frac, seed=0):
    """Label OOD that is size-matched by construction: apply the BOOM low-density rule *within* each size
    stratum, taking the same fraction from every stratum, so OOD and train share one size distribution."""
    n = n_heavy(smiles)
    strat = _size_strata(n)
    ood = np.zeros(len(y), dtype=bool)
    for s in np.unique(strat):
        idx = np.where(strat == s)[0]
        k = int(round(ood_frac * len(idx)))
        kde = KernelDensity(kernel="gaussian", bandwidth="scott", rtol=1e-3).fit(y[idx].reshape(-1, 1))
        dens = kde.score_samples(y[idx].reshape(-1, 1))
        ood[idx[np.argsort(dens)[:k]]] = True
    rng = np.random.default_rng(seed)
    split = np.where(ood, "ood", "train").astype(object)
    rest = np.where(~ood)[0]
    split[rng.choice(rest, size=int(round(0.05 * len(rest))), replace=False)] = "id"
    return _carve_val(split)


def sizeood_split(smiles, base, seed=0):
    """Size extrapolation: train on small molecules, test on larger ones (labels shift passively with size).
    QM9: train <= 8 heavy atoms, OOD = 10,000 random 9-heavy-atom molecules (Schweidtmann et al. 2022 design).
    10k sets: train <= 70th percentile of size, OOD >= 90th percentile; the band in between is dropped."""
    n = n_heavy(smiles)
    rng = np.random.default_rng(seed)
    split = np.full(len(n), "drop", dtype=object)
    if base.startswith("qm9"):
        split[n <= 8] = "train"
        nine = np.where(n == 9)[0]
        split[rng.choice(nine, size=min(10000, len(nine)), replace=False)] = "ood"
    else:
        split[n <= np.quantile(n, 0.7)] = "train"
        split[n >= np.quantile(n, 0.9)] = "ood"
    tr = np.where(split == "train")[0]
    split[rng.choice(tr, size=int(round(0.05 * len(tr))), replace=False)] = "id"
    return _carve_val(split)


SYN_LAMBDAS = [0.1, 0.25, 0.5, 1.0, 2.0]
SYN_SPLITS = {"tail": "10k_mr", "sizeood": "10k_mr@sizeood"}


def synthetic_task(task):
    """E-B (PREREGISTRATION_abc.md): y = z(Crippen MR) + lam * z(g) on the 10k molecules, with the split column
    copied unchanged from 10k_mr (label tail, "tail") or 10k_mr@sizeood, so the OOD set is the same for every lam.
    Names: syn_add@<split> (lam = 0), syn_int<lam>@<split> (g = z(Crippen logP) * z(TPSA), a degree-2 interaction
    of two additive quantities), syn_bnd<lam>@<split> (g = sin(#aromatic rings * #H-bond donors), bounded).
    z-scores use all molecules of the 10k_mr table, so labels do not depend on the split."""
    from rdkit import Chem
    from rdkit.Chem import Crippen, rdMolDescriptors
    name, kind = task.split("@", 1)
    full = load_task("10k_mr")
    sp = load_task(SYN_SPLITS[kind])
    mols = [Chem.MolFromSmiles(s) for s in full.smiles]
    z = lambda v: (v - v.mean()) / v.std()
    mr = z(np.array([Crippen.MolMR(m) for m in mols]))
    if name == "syn_add":
        y = mr
    elif name.startswith("syn_int"):
        lam = float(name[len("syn_int"):])
        g = z(np.array([Crippen.MolLogP(m) for m in mols])) * z(np.array([rdMolDescriptors.CalcTPSA(m) for m in mols]))
        y = mr + lam * z(g)
    elif name.startswith("syn_bnd"):
        lam = float(name[len("syn_bnd"):])
        g = np.sin(np.array([rdMolDescriptors.CalcNumAromaticRings(m) * rdMolDescriptors.CalcNumHBD(m) for m in mols], float))
        y = mr + lam * z(g)
    else:
        raise ValueError(task)
    lab = dict(zip(full.smiles, y))
    return pd.DataFrame({"smiles": sp.smiles, "y": [lab[s] for s in sp.smiles], "split": sp.split})


SYN_TASKS = [f"syn_add@{k}" for k in SYN_SPLITS] + [f"syn_{f}{l:g}@{k}" for f in ("int", "bnd") for l in SYN_LAMBDAS for k in SYN_SPLITS]


def build_task(task):
    if task == "alkane_mr":
        return alkane_task()
    if task.startswith("syn_"):
        return synthetic_task(task)
    if "@" in task:
        base, kind = task.split("@", 1)
        df = load_task(base)
        if kind == "combo":
            return pd.DataFrame({"smiles": df.smiles, "y": df.y, "split": combo_split(df.smiles.tolist())})
        if kind == "sizematch":
            frac = 0.075 if base.startswith("qm9") else 0.10
            split = sizematch_split(df.smiles.tolist(), df.y.to_numpy(float), frac)
        elif kind == "sizeood":
            split = sizeood_split(df.smiles.tolist(), base)
        else:
            raise ValueError(f"unknown split kind {kind!r}")
        out = pd.DataFrame({"smiles": df.smiles, "y": df.y, "split": split})
        return out[out.split != "drop"].reset_index(drop=True)

    if task in ("10k_density", "10k_hof"):
        # BOOM draws density and hof splits from one RNG stream, interleaved per molecule
        df = load_10k()
        masks = {p: kde_ood_mask(df[p].to_numpy(float), 1000) for p in ("density", "hof")}
        random.seed(42)
        splits = {p: np.empty(len(df), dtype=object) for p in masks}
        for i in range(len(df)):
            for p in ("density", "hof"):
                splits[p][i] = "ood" if masks[p][i] else ("id" if random.random() < 0.05 else "train")
        prop = task.split("_")[1]
        return pd.DataFrame({"smiles": df.smiles, "y": df[prop], "split": _carve_val(splits[prop])})

    if task.startswith("qm9_") and task[4:] in QM9_PROPS:
        df = load_qm9()
        y = df[task[4:]].to_numpy(float)
        random.seed(42)
        split = _assign(kde_ood_mask(y, 10000), random.random)
        return pd.DataFrame({"smiles": df.smiles, "y": y, "split": _carve_val(split)})

    base, kind = task.split("_", 1)
    smiles = (load_10k() if base == "10k" else load_qm9()).smiles.to_numpy()
    y = _nonadditive_logp(smiles) if kind == "logp_nl" else _crippen(smiles, kind)
    n_ood = 1000 if base == "10k" else 10000
    random.seed(42)
    split = _assign(kde_ood_mask(y, n_ood), random.random)
    return pd.DataFrame({"smiles": smiles, "y": y, "split": _carve_val(split)})


def load_task(task, max_mols=None, seed=0):
    """Returns the split table; `max_mols` subsamples every split proportionally (smoke tests)."""
    path = osp.join(SPLITS, f"{task}.csv")
    if not osp.exists(path):
        os.makedirs(SPLITS, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"  # parallel shards may build the same task; writes are atomic
        build_task(task).to_csv(tmp, index=False)
        os.replace(tmp, path)
    df = pd.read_csv(path)
    if max_mols and len(df) > max_mols:
        df = df.sample(n=max_mols, random_state=seed).reset_index(drop=True)
    return df
