"""Front-C kill-criterion confirmation on phase-1 prey (N<=150).

motif_ga.py is hardwired to the N>150 external baseline; this wrapper
points it at the Doye records + record xyz files and runs the same
motif-preserving GA on a sample of the 8 phase-1 prey (38, 75).
If the GA converges onto the record exactly like record-seeded BH did
in phase 1, front C is contracted per the kill criterion.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)

import motif_ga as M  # noqa: E402
import numpy as np  # noqa: E402

# redirect baseline + record points to Doye data
M.BASELINE = os.path.join(REPO, ".knowledge", "lj-clusters",
                          "doye_records.json")
M.RAW = os.path.join(REPO, "tracks", "lj", "results", "lj-bounty",
                     "records_xyz")
M.RESULTS = os.path.join(HERE, "results", "motif_ga_confirm.json")

# load_record_points reads RAW/{n}.TXT; remap to .xyz
_orig_load = M.load_record_points


def load_record_points(n):
    path = os.path.join(M.RAW, f"{n}.xyz")
    if not os.path.exists(path):
        return None
    pts = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 4:
                try:
                    pts.append((float(parts[1]), float(parts[2]),
                                float(parts[3])))
                except ValueError:
                    continue  # header/comment lines
    return np.array(pts) if len(pts) == n else None


M.load_record_points = load_record_points

PREY = [38, 75, 76, 77, 98, 102, 103, 104]  # all 8 phase-1 prey
SEED = 20261207


def main():
    baseline = M.load_baseline()
    # doye_records.json stores plain floats; motif_ga expects {"energy": ...}
    baseline = {k: (v if isinstance(v, dict) else {"energy": v})
                for k, v in baseline.items()}
    results = []
    if os.path.exists(M.RESULTS):
        with open(M.RESULTS, "r", encoding="utf-8") as fh:
            try:
                results = json.load(fh)
            except ValueError:
                results = []
    done = {(e["n"], e["seed"]) for e in results}
    for n in PREY:
        if n not in baseline:  # load_baseline() returns int keys
            M.log(f"N={n} not in Doye baseline, skipping")
            continue
        if (n, SEED) in done:
            M.log(f"N={n} seed {SEED} already done, skipping")
            continue
        M.log(f"=== front-C confirm N={n} (Doye record) ===")
        entry = M.run_n(n, baseline, SEED)
        entry["anchor"] = 0.4
        results.append(entry)
        with open(M.RESULTS, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=1)
    M.log("front-C confirm done -> motif_ga_confirm.json")


if __name__ == "__main__":
    main()
