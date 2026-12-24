from decimal import Decimal
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qm40_targets import normalized_targets


class QM40Targets(unittest.TestCase):
    def setUp(self):
        self.row = {"Polarizability": "12.45", "CV": "4.2", "ZPE": "6.275095",
                    "HOMO": "-0.25", "LUMO": "-0.04", "HL_gap": "do not read"}

    def test_units_and_gap_direction(self):
        self.assertEqual(normalized_targets(self.row), {
            "qm9_alpha": Decimal("12.45"), "qm9_cv": Decimal("4.2"),
            "qm9_zpve": Decimal(".01"), "qm9_gap": Decimal(".21"),
            "qm9_homo": Decimal("-.25")})

    def test_invalid_nonfinite_and_missing(self):
        for bad in ("", "Infinity", "NaN", "unreadable"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalized_targets({**self.row, "HOMO": bad})


if __name__ == "__main__":
    unittest.main()
