"""Path 4: build the full Doye training dataset (N<=150 global minima).

Parses every points file from the official Doye LJ.tar download, recomputes
each structure's LJ energy with the from-scratch ljcore (double precision,
independent of any optimizer code path), and cross-checks against the
published Doye table energies in .knowledge/lj-clusters/doye_records.json.

Output: .knowledge/lj-clusters/doye_full/dataset.json
         {"N": {"coords": [[x,y,z],...], "E_doye": float, "E_recomputed": float,
                "motif": str, "is_record": bool}, ...}
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ljcore import lj_energy

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
DOYE_FULL = os.path.join(REPO, ".knowledge", "lj-clusters", "doye_full")
RECORDS = os.path.join(REPO, ".knowledge", "lj-clusters", "doye_records.json")

# motif families for path 3 conditioning (heuristic labels from Doye table /
# cluster geometry; the 'i' suffixed files are the icosahedral alternative
# minima recorded by Doye for deceptive sizes)
MOTIF_BY_N = {
    38: "fcc", 75: "deca", 76: "deca", 77: "deca",
    98: "deca", 102: "deca", 103: "deca", 104: "deca",
}


def parse_point_file(path):
    """Parse a raw Doye points file: whitespace-separated 3-float lines."""
    coords = []
    with open(path, "r", encoding="latin-1") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 3:
                continue
            try:
                coords.append([float(p) for p in parts])
            except ValueError:
                continue
    return np.array(coords, dtype=np.float64)


def main():
    with open(RECORDS, "r", encoding="utf-8") as fh:
        records = json.load(fh)

    dataset = {}
    n_files, n_ok, n_mismatch = 0, 0, 0
    for fname in sorted(os.listdir(DOYE_FULL)):
        fpath = os.path.join(DOYE_FULL, fname)
        if not os.path.isfile(fpath) or fname == "LJ.tar" or fname == "dataset.json":
            continue
        base = fname  # extracted Doye files carry no extension
        is_variant = base.endswith("i")
        n_key = base[:-1] if is_variant else base
        try:
            n_key = int(n_key)
        except ValueError:
            continue
        coords = parse_point_file(fpath)
        if coords.shape[0] != n_key:
            print(f"SKIP {fname}: {coords.shape[0]} atoms != N={n_key}")
            continue
        E = lj_energy(coords)
        E_doye = records.get(str(n_key))
        is_record = (not is_variant) and E_doye is not None and abs(E - E_doye) < 5e-6
        if E_doye is not None and not is_variant and abs(E - E_doye) >= 5e-6:
            n_mismatch += 1
            print(f"MISMATCH {fname}: recomputed {E:.6f} vs Doye {E_doye}")
        if is_variant:
            motif = "icosa"
        else:
            motif = MOTIF_BY_N.get(n_key, "mix")
        dataset[str(n_key) + ("i" if is_variant else "")] = {
            "coords": coords.tolist(),
            "E_doye": E_doye,
            "E_recomputed": E,
            "motif": motif,
            "is_record": is_record,
        }
        n_files += 1
        n_ok += 1
        tag = "RECORD" if is_record else ("variant" if is_variant else "ok")
        print(f"{fname:>8} N={n_key:<4} E={E:12.6f} {tag}")

    out = os.path.join(DOYE_FULL, "dataset.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(dataset, fh)
    print(f"\nParsed {n_ok}/{n_files} files; mismatches vs Doye table: {n_mismatch}")
    print(f"Dataset written: {out}")
    print(f"Record structures: {sum(1 for v in dataset.values() if v['is_record'])}")


if __name__ == "__main__":
    main()
