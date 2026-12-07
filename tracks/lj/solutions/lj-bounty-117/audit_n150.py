"""Front E: audit published N>150 putative GMs.

Re-relaxes every published structure from .knowledge/lj-clusters/n150_raw/
and checks:
  (a) relaxation lowers the energy  -> bounty candidate (E < record - 1e-6)
  (b) relaxation returns the same structure (within tol) -> published value
      is a stable local minimum (necessary, not sufficient, for true GM)

Output: .knowledge/lj-clusters/audit_n150.json (append/resume-safe).

Usage:
  python audit_n150.py --start 151 --end 170      # audit a range
  python audit_n150.py --all                       # audit everything
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ljcore import lj_energy, lj_gradient, lbfgs_relax  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
RAW_DIR = os.path.join(ROOT, ".knowledge", "lj-clusters", "n150_raw", "LJ151-309")
BASELINE = os.path.join(ROOT, ".knowledge", "lj-clusters", "n150_baseline.json")
OUT = os.path.join(ROOT, ".knowledge", "lj-clusters", "audit_n150.json")

TOL_SAME = 1e-6      # structures equal if max coord shift below this after relax
BEAT_MARGIN = 1e-6   # E < record - margin counts as new record


def load_txt(path):
    pts = []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 3:
                pts.append([float(v) for v in parts])
    return np.array(pts, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    baseline = json.load(open(BASELINE))
    done = {}
    if os.path.exists(OUT):
        done = json.load(open(OUT))

    if args.all:
        ns = sorted(int(k) for k in baseline)
    else:
        ns = sorted(int(k) for k in baseline
                    if (args.start is None or int(k) >= args.start)
                    and (args.end is None or int(k) <= args.end))

    results = dict(done)
    n_pass = n_fail = n_beat = 0
    for n in ns:
        key = str(n)
        if key in results:
            continue
        entry = baseline[key]
        path = entry.get("file") or os.path.join(RAW_DIR, f"{n}.TXT")
        if not os.path.exists(path):
            results[key] = {"status": "missing_file"}
            continue
        try:
            x0 = load_txt(path)
            assert x0.shape[0] == n, f"atom count mismatch in {path}"
            E0 = lj_energy(x0)
            xr, Er = lbfgs_relax(x0, lj_energy, lj_gradient, maxiter=200, gtol=1e-9)
            dE = Er - E0
            same = float(np.max(np.abs(xr - x0))) < TOL_SAME * max(1.0, abs(E0))
            rec = entry["energy"]
            beat = Er < rec - BEAT_MARGIN
            results[key] = {
                "n": n,
                "published": rec,
                "recomputed_input": float(E0),
                "relaxed": float(Er),
                "delta_relax": float(dE),
                "same_structure": bool(same),
                "beaten": bool(beat),
            }
            if beat:
                n_beat += 1
                xyz = os.path.join(ROOT, "tracks", "lj", "results", "lj-bounty",
                                   "records_xyz_candidates",
                                   f"audit_LJ{n}.xyz")
                os.makedirs(os.path.dirname(xyz), exist_ok=True)
                with open(xyz, "w") as fh:
                    fh.write(f"{n}\naudit front E: relaxation beat published record\n")
                    for p in xr:
                        fh.write(f"LJ {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}\n")
            elif same:
                n_pass += 1
            else:
                n_fail += 1
            print(f"N={n}: published={rec:.6f} relaxed={Er:.6f} "
                  f"dE={dE:+.2e} same={same} beat={beat}", flush=True)
        except Exception as exc:  # noqa: BLE001
            results[key] = {"status": "error", "error": str(exc)}
            print(f"N={n}: ERROR {exc}", flush=True)
        json.dump(results, open(OUT, "w"), indent=1)

    print(f"\naudit: {len(ns)} processed, pass={n_pass} fail={n_fail} beat={n_beat}")
    if n_beat:
        print("BOUNTY CANDIDATES FOUND — run validate.py independent recompute")


if __name__ == "__main__":
    main()
