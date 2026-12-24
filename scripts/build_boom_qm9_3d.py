"""DFT geometries for the BOOM QM9 splits (gate 4 of PREREGISTRATION_gate.md), keyed by BOOM's SMILES.

BOOM keys QM9 by the first SMILES of each xyz file and, for a repeated SMILES, keeps the label of its last occurrence
in archive order (boom/data/prepare_splits_qm9.py). The geometry is taken from the same occurrence.

    python -I scripts/build_boom_qm9_3d.py --xyz data/raw/boom_qm9/qm9/dsgdb9nsd.xyz.tar.bz2 --out data/qm9_3d_boom.npz
"""
import argparse
import tarfile

import numpy as np

Z_OF = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}
NMAX = 29

ap = argparse.ArgumentParser()
ap.add_argument("--xyz", required=True)
ap.add_argument("--out", default="data/qm9_3d_boom.npz")
args = ap.parse_args()

mols = {}
n_files = 0
with tarfile.open(args.xyz, "r") as tar:
    for member in tar.getmembers():  # archive order, as in BOOM
        lines = [line.decode() for line in tar.extractfile(member).readlines()]
        n = int(lines[0])
        z = np.zeros(NMAX, np.uint8)
        r = np.zeros((NMAX, 3), np.float32)
        for i in range(n):
            f = lines[2 + i].replace("*^", "e").split()
            z[i], r[i] = Z_OF[f[0]], [float(f[1]), float(f[2]), float(f[3])]
        smiles = lines[n + 3].rstrip().split("\t")[0]
        mols.pop(smiles, None)  # last occurrence wins (dict order then follows the last occurrence; order is not used)
        mols[smiles] = (n, z, r)
        n_files += 1
smiles = np.array(list(mols), dtype=str)
n_atoms = np.array([v[0] for v in mols.values()], np.uint8)
Z = np.stack([v[1] for v in mols.values()])
R = np.stack([v[2] for v in mols.values()])
np.savez_compressed(args.out, smiles=smiles, n_atoms=n_atoms, Z=Z, R=R)
print(f"{n_files} files, {len(smiles)} unique SMILES -> {args.out}")
