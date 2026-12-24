"""Extract DFT geometries from the official QM9 archive and align them with our DeepChem-based QM9 table.

    python scripts/build_qm9_3d.py --xyz dsgdb9nsd.xyz.tar.bz2 --out data/qm9_3d.npz

Writes data/qm9_3d.npz (Z uint8 [N,29], R float32 [N,29,3]) and data/qm9_3d_index.csv (our smiles -> row in the npz).
Our table has 133,802 molecules, the archive 133,885; rows are matched on the raw SMILES string, then on the canonical
SMILES (first occurrence wins). The 4 rows of our table whose canonical SMILES collides with another one get the
geometry of that first occurrence.
"""
import argparse
import os.path as osp
import sys
import tarfile

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from addood.data import load_qm9  # noqa: E402

Z_OF = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}
ap = argparse.ArgumentParser()
ap.add_argument("--xyz", required=True)
ap.add_argument("--out", default="data/qm9_3d.npz")
args = ap.parse_args()

NMAX = 29
Z, R, smi, cnt = [], [], [], []
with tarfile.open(args.xyz, "r") as tar:
    members = sorted(tar.getmembers(), key=lambda m: m.name)
    for m in members:
        lines = [l.decode() for l in tar.extractfile(m).readlines()]
        n = int(lines[0])
        z = np.zeros(NMAX, np.uint8)
        r = np.zeros((NMAX, 3), np.float32)
        for i in range(n):
            f = lines[2 + i].replace("*^", "e").split()
            z[i] = Z_OF[f[0]]
            r[i] = [float(f[1]), float(f[2]), float(f[3])]
        Z.append(z), R.append(r), cnt.append(n)
        smi.append(lines[n + 3].split("\t")[0].strip())
Z, R = np.stack(Z), np.stack(R)
print("molecules in archive:", len(Z), "| max atoms:", max(cnt))

canon = lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s))
raw_idx = {}
for i, s in enumerate(smi):
    raw_idx.setdefault(s, i)
can_idx = {}
for i, s in enumerate(smi):
    can_idx.setdefault(canon(s), i)

ours = load_qm9()
idx = []
n_raw = n_can = 0
for s in ours.smiles:
    if s in raw_idx:
        idx.append(raw_idx[s]); n_raw += 1
    else:
        idx.append(can_idx[canon(s)]); n_can += 1
print(f"matched on raw SMILES: {n_raw}, on canonical SMILES: {n_can}, of {len(ours)}")
pd.DataFrame({"smiles": ours.smiles, "row": idx}).to_csv(osp.join(osp.dirname(args.out), "qm9_3d_index.csv"), index=False)
np.savez_compressed(args.out, Z=Z, R=R, n_atoms=np.array(cnt, np.uint8))
print("saved", args.out)
