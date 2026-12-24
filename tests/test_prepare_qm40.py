"""Synthetic-only unit tests for label-blind QM40 handling."""

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import prepare_qm40 as qm

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdDetermineBonds
except ImportError:
    Chem = None


class QM40StructurePrepTest(unittest.TestCase):
    def test_raw_anchor_mapping_never_creates_anchor_from_sparse_sums(self):
        bins, stranded = qm.anchor_bins({20: 50, 21: 80, 22: 100, 23: 70, 24: 75, 26: 100, 27: 1})
        self.assertEqual(stranded, [20, 21])
        self.assertEqual(bins, {22: {"sizes": [22, 23, 24], "count": 245},
                                26: {"sizes": [26, 27], "count": 101}})

    def test_seed_is_input_order_invariant_and_uses_exact_rounding(self):
        seq = [f"ZINC{i:012d}" for i in range(23)]
        one = qm.split_seed0(seq)
        self.assertEqual(one, qm.split_seed0(reversed(seq)))
        self.assertEqual(qm.Counter(one.values()), {"train": 19, "val": 2, "id": 2})

    def test_last_resort_stop_for_stranded_aprime_and_keep_counts(self):
        pure = qm.Structure("C", (6,) * 20, (), frozenset((6,)))
        large = qm.Structure("C", (6,) * 21, (), frozenset((6,)))
        clean = {f"ZINC{i:012d}": pure if i < 120 else large for i in range(121)}
        report, rows = qm.cohorts(clean)
        self.assertIsNone(rows)
        self.assertEqual(report["aprime_raw_size_counts_all"], {20: 120, 21: 1})
        self.assertEqual(report["aprime_ood_group_unmerged_sizes"], [21])
        self.assertEqual(report["qprime_groups"], {20: {"sizes": [20, 21], "count": 121}})

    def test_qprime_elements_no_extra_size_cutoff_and_aprime_ood_only(self):
        pure_small = qm.Structure("C", (6,) * 7, (), frozenset((6, 1)))
        pure_large = qm.Structure("C", (6,) * 21, (), frozenset((6, 1)))
        sulfur = qm.Structure("S", (6,) * 20 + (16,), (), frozenset((6, 16, 1)))
        clean = {f"ZINC{i:012d}": (pure_small if i < 100 else pure_large if i < 200 else sulfur)
                 for i in range(201)}
        report, rows = qm.cohorts(clean)
        self.assertEqual(report["qprime_element_filter_excluded"], 1)
        self.assertEqual(report["qprime_raw_size_counts"], {7: 100, 21: 100})
        self.assertEqual(report["aprime_split_counts"], {"train": 85, "val": 10, "id": 5, "ood": 101})
        self.assertEqual(rows[0][1:4], (7, "ood", 7))
        self.assertEqual(rows[-1][1:], (21, "", "", "ood", 21))

    def test_extracts_two_authorized_members_only_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            archive = root / "fixture.zip"
            with zipfile.ZipFile(archive, "w") as z:
                for p in sorted(qm.ASSETS | {"QM40_bond.csv"}):
                    z.writestr(f"inner/{p}", b"fixture bytes")
            target = root / "raw"
            with patch.object(qm, "ARCHIVE_MD5", qm.file_hash(archive, "md5")), patch.object(
                qm, "ARCHIVE_SIZE", archive.stat().st_size
            ):
                provenance = qm.extract_assets(archive, target)
                self.assertEqual({p.name for p in target.iterdir()}, qm.ASSETS)
                self.assertEqual(set(provenance["used_files"]), qm.ASSETS)
                with self.assertRaisesRegex(qm.PrepareError, "already extracted"):
                    qm.extract_assets(archive, target)

    @unittest.skipUnless(Chem is not None, "existing RDKit runtime not available")
    def test_sequential_exclusions_and_blind_geometry(self):
        ids = [f"ZINC{i:012d}" for i in range(7)]
        RDLogger.DisableLog("rdApp.error")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            main = root / "main.csv"
            with main.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(("Zinc_id", "smile", "Polarizability"))
                for zid, smi in zip(ids, ("CC", "C(C)", "C1", "CCl", "CO", "CN", "CF"), strict=True):
                    w.writerow((zid, smi, "this target must not be parsed"))
            with patch.object(qm, "ISSUE_2", {ids[3]}):
                valid, dropped, _ = qm.main_projection(main, Chem)
            self.assertEqual(dropped, {ids[0]: "duplicate_canonical_isomeric_smiles",
                                       ids[1]: "duplicate_canonical_isomeric_smiles",
                                       ids[2]: "smiles_parse_failed_or_no_heavy_atom",
                                       ids[3]: "issue_2_known_inconsistency"})
            coord = root / "xyz.csv"
            with coord.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("Zinc_id", "atom", "final_x", "final_y", "final_z", "charge"))
                writer.writerows(((ids[4], "O", 0, 0, 0, "never open"),
                                  (ids[4], "C", 1.3, 0, 0, "never open"),
                                  (ids[4], "H", "ignored", "ignored", "ignored", "never open"),
                                  (ids[5], "C", 0, 0, 0, "never open"),
                                  (ids[5], "N", 7, 0, 0, "never open")))

            def current_args(mol, **params):
                self.assertEqual(params, dict(useHueckel=False, charge=0, covFactor=1.3, useVdw=False))
                if "useVdw" not in rdDetermineBonds.DetermineConnectivity.__doc__:
                    # Synthetic near/far behavior is shared by the old local
                    # library; never take this fallback in real preprocessing.
                    params.pop("useVdw")
                return rdDetermineBonds.DetermineConnectivity(mol, **params)

            matched, _, shape = qm.xyz_projection(coord, valid, dropped, Chem, current_args)
            self.assertEqual(set(matched), {ids[4]})
            self.assertEqual(shape, {"molecules": 2, "atom_rows": 5})
            self.assertEqual(dropped[ids[5]], "optimized_xyz_heavy_graph_mismatch")
            self.assertEqual(dropped[ids[6]], "optimized_xyz_missing")


if __name__ == "__main__":
    unittest.main()
