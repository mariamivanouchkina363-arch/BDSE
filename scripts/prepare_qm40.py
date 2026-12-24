"""Label-blind QM40 v1 acquisition verification and structure-only X5 prep.

No target column is parsed, sampled or emitted. This script does not
materialize training data, report property scales, or fit any model.
"""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import sys
import platform
import zipfile


DOI = "10.6084/m9.figshare.25993060.v1"
ARCHIVE_MD5 = "337773160d22b762399e4745530df6c2"
ARCHIVE_SIZE = 332280502
ASSETS = {"QM40_main.csv", "QM40_xyz.csv"}
ISSUE_2 = frozenset((
    "ZINC000014275647", "ZINC000014275621", "ZINC000004065210",
    "ZINC000832840773", "ZINC000868630281", "ZINC000676841763", "ZINC000854690905",
    "ZINC000914924154", "ZINC000000040452", "ZINC001233259206", "ZINC001233259205",
    "ZINC000278246955", "ZINC000603152335",
))
CHONF = frozenset((1, 6, 7, 8, 9))
CLEANUP_COLUMNS = ("zinc_id", "n_heavy", "qprime_split", "qprime_bin", "aprime_split", "aprime_bin")


class PrepareError(Exception):
    pass


def require(ok, detail):
    if not ok:
        raise PrepareError(detail)


def file_hash(path, method="sha256"):
    with path.open("rb") as f:
        digest = hashlib.new(method)
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def extract_assets(archive, raw):
    """Verify the one official archive and copy only the requested members."""
    require(archive.stat().st_size == ARCHIVE_SIZE and file_hash(archive, "md5") == ARCHIVE_MD5,
            "official Figshare archive MD5 or byte length mismatch")
    with zipfile.ZipFile(archive) as z:
        candidates = {}
        inventory = []
        for info in z.infolist():
            item = PurePosixPath(info.filename)
            inventory.append({"name": info.filename, "uncompressed_bytes": info.file_size,
                              "zip_crc32": f"{info.CRC:08x}"})
            if item.name in ASSETS:
                require(not info.is_dir() and item.name not in candidates, "ambiguous Figshare asset")
                candidates[item.name] = info
        require(set(candidates) == ASSETS, "approved CSV members not found in verified archive")
        raw.mkdir(parents=True, exist_ok=True)
        for name in sorted(candidates):
            require(not (raw / name).exists() and not (raw / name).is_symlink(),
                    "refuse to replace already extracted raw asset")
        for name, info in sorted(candidates.items()):
            with z.open(info) as source, (raw / name).open("xb") as dest:
                shutil.copyfileobj(source, dest, length=1024 * 1024)
        return {"doi": DOI, "archive_md5": ARCHIVE_MD5, "archive_sha256": file_hash(archive),
                "archive_inventory": inventory,
                "used_files": {name: {"sha256": file_hash(raw / name),
                                      "bytes": (raw / name).stat().st_size} for name in sorted(ASSETS)}}


def field_index(header, alternatives):
    options = [i for i, name in enumerate(header) if name.strip().casefold() in alternatives]
    require(len(options) == 1, f"missing or ambiguous structure field: {alternatives[0]}")
    return options[0]


def parse_id(text):
    key = text.strip()
    require(re.fullmatch(r"ZINC[0-9]+", key) is not None, "invalid ZINC identifier")
    return key


@dataclass(frozen=True)
class Structure:
    smiles: str
    heavy_elements: tuple[int, ...]
    heavy_bonds: tuple[tuple[int, int], ...]
    all_elements: frozenset[int]

    @property
    def n_heavy(self):
        return len(self.heavy_elements)


def from_smiles(Chem, smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumHeavyAtoms() or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        return None
    heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    indices = {atom.GetIdx(): i for i, atom in enumerate(heavy)}
    edges = tuple(sorted((indices[b.GetBeginAtomIdx()], indices[b.GetEndAtomIdx()])
                         for b in mol.GetBonds()
                         if b.GetBeginAtomIdx() in indices and b.GetEndAtomIdx() in indices))
    return Structure(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
                     tuple(a.GetAtomicNum() for a in heavy), edges,
                     frozenset(a.GetAtomicNum() for a in mol.GetAtoms()))


def main_projection(path, Chem):
    valid, dropped, seen = {}, {}, set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, strict=True)
        header = next(rows, [])
        require(len(header) == len(set(header)), "duplicate main CSV fields")
        ii = field_index(header, ("zinc_id",))
        si = field_index(header, ("smile", "smiles"))
        for row in rows:
            require(len(row) == len(header), "invalid main CSV width")
            key = parse_id(row[ii])
            require(key not in seen, "duplicate ZINC identifier in main CSV")
            seen.add(key)
            mol = from_smiles(Chem, row[si])
            if mol is None:
                dropped[key] = "smiles_parse_failed_or_no_heavy_atom"
            else:
                valid[key] = mol
    require(bool(seen) and ISSUE_2 <= seen, "main CSV missing published issue #2 identifiers")
    duplicates = Counter(m.smiles for m in valid.values())
    for key, mol in list(valid.items()):
        if duplicates[mol.smiles] > 1:
            dropped[key] = "duplicate_canonical_isomeric_smiles"
            del valid[key]
    for key in ISSUE_2 & valid.keys():
        dropped[key] = "issue_2_known_inconsistency"
        del valid[key]
    return valid, dropped, header


def graph(Chem, elements, edges):
    out = Chem.RWMol()
    for atomic_number in elements:
        atom = Chem.Atom(atomic_number)
        atom.SetNoImplicit(True)
        out.AddAtom(atom)
    for i, j in edges:
        out.AddBond(i, j, Chem.BondType.SINGLE)
    return out.GetMol()


def geometry_matches(Chem, determine, structure, xyz):
    # Intentionally heavy atoms only from both representations. Graph equality
    # is element-labelled isomorphism, not XYZ order or bond-order assignment.
    periodic = Chem.GetPeriodicTable()
    elements = tuple(periodic.GetAtomicNumber(symbol) for symbol, *_ in xyz)
    require(all(z > 1 for z in elements), "non-heavy atom in geometry projection")
    if Counter(elements) != Counter(structure.heavy_elements):
        return False
    found = graph(Chem, elements, ())
    conformer = Chem.Conformer(len(elements))
    conformer.Set3D(True)
    for i, (_, x, y, z) in enumerate(xyz):
        conformer.SetAtomPosition(i, (x, y, z))
    found.AddConformer(conformer)
    determine(found, useHueckel=False, charge=0, covFactor=1.3, useVdw=False)
    expected = graph(Chem, structure.heavy_elements, structure.heavy_bonds)
    return found.GetNumBonds() == expected.GetNumBonds() and found.HasSubstructMatch(expected, useChirality=False)


def xyz_projection(path, valid, dropped, Chem, determine):
    matched, observed = {}, set()
    atom_rows = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, strict=True)
        header = next(rows, [])
        require(len(header) == len(set(header)), "duplicate XYZ CSV fields")
        ii = field_index(header, ("zinc_id",))
        si = field_index(header, ("atom",))
        cols = tuple(field_index(header, (f"final_{a}",)) for a in "xyz")

        def projected():
            for row in rows:
                require(len(row) == len(header), "invalid XYZ CSV width")
                yield parse_id(row[ii]), row[si].strip(), tuple(row[i] for i in cols)

        for key, group in groupby(projected(), key=lambda t: t[0]):
            require(key not in observed, "noncontiguous duplicate XYZ ZINC groups")
            require(key in valid or key in dropped, "XYZ identifier absent from main CSV")
            observed.add(key)
            points = []
            for _, atom, texts in group:
                atom_rows += 1
                if key not in valid or atom == "H":
                    continue
                require(re.fullmatch("[A-Z][a-z]?", atom) is not None, "invalid XYZ element symbol")
                xyz = tuple(float(s) for s in texts)
                require(all(math.isfinite(p) for p in xyz), "nonfinite optimized XYZ")
                points.append((atom, *xyz))
            if key in valid:
                if points and geometry_matches(Chem, determine, valid[key], points):
                    matched[key] = valid[key]
                else:
                    dropped[key] = "optimized_xyz_heavy_graph_mismatch"
    for key in valid.keys() - observed:
        dropped[key] = "optimized_xyz_missing"
    return matched, header, {"molecules": len(observed), "atom_rows": atom_rows}


def anchor_bins(counts, minimum=100):
    """Map each populated size into its nearest smaller/equal raw anchor."""
    require(type(minimum) is int and minimum > 0, "nonpositive bin minimum")
    groups = {}
    stranded = []
    current = None
    for n, count in sorted(counts.items()):
        require(type(n) is int and n > 0 and type(count) is int and count > 0, "invalid raw heavy size counts")
        if count >= minimum:
            current = n
            groups[n] = {"sizes": [n], "count": count}
        elif current is None:
            stranded.append(n)
        else:
            groups[current]["sizes"].append(n)
            groups[current]["count"] += count
    return groups, stranded


def split_seed0(keys):
    keys = sorted(keys)
    random.Random(0).shuffle(keys)
    m = len(keys)
    train = m * 85 // 100
    val = m * 10 // 100
    return {key: "train" if i < train else "val" if i < train + val else "id"
            for i, key in enumerate(keys)}


def cohorts(clean):
    q_select = {key for key, mol in clean.items() if mol.all_elements <= CHONF}
    q_raw = Counter(clean[key].n_heavy for key in q_select)
    a_full = Counter(m.n_heavy for m in clean.values())
    a_ood = Counter({size: count for size, count in a_full.items() if size >= 21})
    q_groups, q_stranded = anchor_bins(q_raw)
    a_groups, a_stranded = anchor_bins(a_ood)
    result = {"qprime_raw_size_counts": dict(q_raw), "qprime_groups": q_groups,
              "aprime_raw_size_counts_all": dict(a_full), "aprime_raw_ood_size_counts": dict(a_ood),
              "aprime_ood_groups": a_groups,
              "qprime_group_unmerged_sizes": q_stranded, "aprime_ood_group_unmerged_sizes": a_stranded,
              "qprime_element_filter_excluded": len(clean) - len(q_select)}
    if not q_groups or not a_groups or q_stranded or a_stranded:
        result["status"] = "blocked_bin_has_no_smaller_raw_anchor"
        return result, None
    q_map = {n: anchor for anchor, g in q_groups.items() for n in g["sizes"]}
    a_map = {n: anchor for anchor, g in a_groups.items() for n in g["sizes"]}
    a_in = split_seed0(key for key, m in clean.items() if m.n_heavy <= 20)
    result["aprime_split_counts"] = dict(Counter(a_in.values()), ood=sum(a_ood.values()))
    result["status"] = "structure_only_ready"
    membership = [(key, m.n_heavy, "ood" if key in q_select else "",
                   q_map[m.n_heavy] if key in q_select else "",
                   a_in[key] if m.n_heavy <= 20 else "ood", a_map.get(m.n_heavy, ""))
                  for key, m in sorted(clean.items())]
    return result, membership


def prepare(raw, out, main_hash, xyz_hash):
    from rdkit import Chem, RDLogger, __version__ as rdkit_version
    from rdkit.Chem.rdDetermineBonds import DetermineConnectivity

    RDLogger.DisableLog("rdApp.error")
    RDLogger.DisableLog("rdApp.warning")
    main, xyz = (raw / f"QM40_{n}.csv" for n in ("main", "xyz"))
    require(file_hash(main) == main_hash and file_hash(xyz) == xyz_hash, "raw CSV SHA256 mismatch")
    require(not out.exists() and not out.is_symlink(), "refuse existing derived output")
    valid, dropped, main_header = main_projection(main, Chem)
    clean, xyz_header, xyz_counts = xyz_projection(xyz, valid, dropped, Chem, DetermineConnectivity)
    groups, rows = cohorts(clean)
    result = {**groups, "schema": "ood-qm40-structure-prep-v1", "doi": DOI,
              "main_columns": main_header, "xyz_columns": xyz_header, "xyz_counts": xyz_counts,
              "main_molecules": len(clean) + len(dropped), "clean_molecules": len(clean),
              "dropped_per_step": {reason: sum(v == reason for v in dropped.values()) for reason in (
                  "smiles_parse_failed_or_no_heavy_atom", "duplicate_canonical_isomeric_smiles",
                  "issue_2_known_inconsistency", "optimized_xyz_heavy_graph_mismatch", "optimized_xyz_missing")},
              "issue_2_ids_present_before_cleaning": len(ISSUE_2),
              "rdkit_version": rdkit_version, "python_version": platform.python_version(),
              "aprime_seed_rng": "random.Random(0).shuffle(sorted(Zinc_id)); floor(0.85*n), floor(0.10*n), rest ID",
              "main_sha256": main_hash, "xyz_sha256": xyz_hash, "labels_read": False}
    require(file_hash(main) == main_hash and file_hash(xyz) == xyz_hash, "input changed during projection")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "qm40_exclusions.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("zinc_id", "reason"))
        writer.writerows(sorted(dropped.items()))
    if rows is not None:
        with (out / "qm40_memberships.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(CLEANUP_COLUMNS)
            writer.writerows(rows)
    with (out / "qm40_cleanup.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    return rows is not None


def main_cli():
    command = argparse.ArgumentParser(description=__doc__)
    action = command.add_subparsers(dest="command", required=True)
    extract = action.add_parser("extract-v1")
    extract.add_argument("archive", type=Path)
    extract.add_argument("raw", type=Path)
    prep = action.add_parser("prepare-structures")
    prep.add_argument("raw", type=Path)
    prep.add_argument("out", type=Path)
    prep.add_argument("--main-sha256", required=True)
    prep.add_argument("--xyz-sha256", required=True)
    args = command.parse_args()
    try:
        if args.command == "extract-v1":
            print(json.dumps(extract_assets(args.archive, args.raw), sort_keys=True, indent=2))
            return 0
        good = prepare(args.raw, args.out, args.main_sha256, args.xyz_sha256)
    except (PrepareError, OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"QM40 preparation refused: {exc}" if isinstance(exc, PrepareError)
              else f"QM40 preparation refused: {type(exc).__name__}", file=sys.stderr)
        return 2
    print("QM40 structure-only prep complete." if good else "QM40 binning blocked; see label-blind cohort counts.")
    return 0 if good else 2


if __name__ == "__main__":
    raise SystemExit(main_cli())
