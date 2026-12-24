# Files from BOOM (unchanged)

Source: https://github.com/FLASK-LLNL/BOOM, commit 2bb1d835e62cd2c6a0d1d0321e2f283f7d802ea3. License: Apache-2.0 (`LICENSE`).
Used by the gate experiments of `PREREGISTRATION_gate.md`; the files are copied byte for byte.

| File here | Path in BOOM | Used by |
|---|---|---|
| `prepare_splits_qm9.py` | `boom/data/prepare_splits_qm9.py` | `scripts/build_boom_qm9.py` (gate 1 splits) |
| `graphormer3d/modules.py` | `experiments/graphormer3d/src/modules.py` | `scripts/gate4_g3d.py` |
| `ModernBERT/model.py`, `tokenizer.py`, `vocab_smi.txt` | `experiments/ModernBERT/` | `scripts/gate4_mbert.py` |
