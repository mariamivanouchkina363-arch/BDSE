"""Rebuild BOOM's QM9 splits with BOOM's own code (PREREGISTRATION_gate.md, gate 1) and write them as
data/splits/qm9_<prop>@boom.csv (columns smiles,y,split).

BOOM's script is vendored unchanged in third_party/boom/prepare_splits_qm9.py (Apache-2.0, commit 2bb1d835e62c).
Its only missing import, the downloader, is replaced by a check of the official archive (figshare file 3195389,
md5 ad1ebd51ee7f5b3a6e32e974e5d54012). The ood/train/iid columns are kept as they are; val is 10% of BOOM's
train, drawn with the same fixed seed as every other task (addood.data._carve_val).

    python -I scripts/build_boom_qm9.py --data-dir data/raw/boom_qm9
    (expects data/raw/boom_qm9/qm9/dsgdb9nsd.xyz.tar.bz2)
"""
import argparse
import csv
import hashlib
import importlib.util
import os
import os.path as osp
import sys
import types

import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)
from addood.data import SPLITS, _carve_val  # noqa: E402

BOOM_FILE = osp.join(ROOT, "third_party", "boom", "prepare_splits_qm9.py")
ARCHIVE_MD5 = "ad1ebd51ee7f5b3a6e32e974e5d54012"
PROPS = {"mu": "qm9_mu", "alpha": "qm9_alpha", "homo": "qm9_homo", "lumo": "qm9_lumo", "gap": "qm9_gap",
         "r2": "qm9_r2", "zpve": "qm9_zpve", "cv": "qm9_Cv"}  # our task suffix -> BOOM column


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def check_archive(datadir, dataname):
    path = osp.join(datadir, dataname, "dsgdb9nsd.xyz.tar.bz2")
    if not osp.exists(path) or md5(path) != ARCHIVE_MD5:
        sys.exit(f"{path}: missing or md5 differs from {ARCHIVE_MD5}")


def load_boom():
    stub = types.ModuleType("boom.data.qm9_3d_utils")
    stub.download_dataset_qm9 = check_archive
    sys.modules.update({"boom": types.ModuleType("boom"), "boom.data": types.ModuleType("boom.data"),
                        "boom.data.qm9_3d_utils": stub})
    spec = importlib.util.spec_from_file_location("boom_prepare_splits_qm9", BOOM_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_boom_csv(path):
    with open(path, newline="") as f:
        rows = csv.reader(f)
        header = next(rows)
        body = [r[:len(header)] for r in rows]  # each row ends with an InChI field that has no header
    return pd.DataFrame(body, columns=header)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=osp.join(ROOT, "data", "raw", "boom_qm9"))
    args = ap.parse_args()
    out_csv = osp.join(args.data_dir, "qm9_data_with_ood_splits_with_inchi.csv")
    if not osp.exists(out_csv):
        RDLogger.DisableLog("rdApp.*")  # InChI warnings only; the splits do not depend on them
        load_boom().generate_splits_qm9(args.data_dir)
    b = read_boom_csv(out_csv)
    print(f"BOOM table: {len(b)} molecules")
    os.makedirs(SPLITS, exist_ok=True)
    for ours, col in PROPS.items():
        flags = b[[f"{col}_ood", f"{col}_train", f"{col}_iid"]].astype(int).to_numpy()
        assert (flags.sum(1) == 1).all(), f"{col}: rows without exactly one split flag"
        split = np.where(flags[:, 0] == 1, "ood", np.where(flags[:, 2] == 1, "id", "train")).astype(object)
        df = pd.DataFrame({"smiles": b.smiles, "y": b[col].astype(float), "split": _carve_val(split)})
        path = osp.join(SPLITS, f"qm9_{ours}@boom.csv")
        df.to_csv(path, index=False)
        print(f"{osp.basename(path)}: {df.split.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
