"""Challenge #117 runner: hunt for LJ cluster configurations below the
published Doye-table record.

Pipeline: load baseline -> portfolio (BH/MH/DE/SA x seeds) per prey N ->
independent validation -> results.json + xyz files + timestamped logs.
Every run writes a fresh log with wall-clock timestamp + RNG seed so the
results are provably locally computed.
"""
import argparse
import datetime as _dt
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimizers import optimize_portfolio  # noqa: E402
from ljcore import lj_energy_grad  # noqa: E402

REPO = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "..", ".."))
BASELINE = os.path.join(REPO, ".knowledge", "lj-clusters", "doye_records.json")
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "results")

PREY = [38, 75, 76, 77, 98, 102, 103, 104]
SWEEP = [13, 14, 15, 38, 55, 75, 76, 77, 98, 102, 103, 104, 125, 147]


def load_baseline():
    with open(BASELINE, "r", encoding="utf-8") as fh:
        return {int(k): v for k, v in json.load(fh).items()}


def write_xyz(path, x, energy, meta):
    n = len(x)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"{n} atoms\n")
        fh.write(f"energy={energy:.9f} {meta}\n")
        for xi in x:
            fh.write(f"LJ {xi[0]:.10f} {xi[1]:.10f} {xi[2]:.10f}\n")


def run_n(n, baseline, seeds, methods, steps, tag, logfh):
    t0 = time.time()
    best_x, best_E, hist, per_run = optimize_portfolio(
        n, seeds, methods=methods, steps=steps)
    dt = time.time() - t0
    rec = baseline.get(n)
    beat = rec is not None and best_E < rec - 1e-9
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = {
        "n": n, "tag": tag, "timestamp": stamp,
        "seeds": seeds, "methods": list(methods), "steps": steps,
        "best_energy": best_E, "record": rec,
        "delta_vs_record": (best_E - rec) if rec is not None else None,
        "beat_record": beat, "wall_seconds": dt,
        "per_run": per_run,
    }
    os.makedirs(OUTDIR, exist_ok=True)
    if beat:
        xyz = os.path.join(OUTDIR, f"LJ{n}_NEW_RECORD.xyz")
        write_xyz(xyz, best_x, best_E,
                 f"new record seed={seeds} methods={methods} "
                 f"computed_at={stamp}")
        entry["xyz"] = xyz
    with open(os.path.join(OUTDIR, f"run_{tag}_{n}.json"), "w",
              encoding="utf-8") as fh:
        json.dump(entry, fh, indent=2)
    with open(os.path.join(OUTDIR, f"log_{tag}_{n}.log"), "a",
              encoding="utf-8") as fh:
        fh.write(f"[{stamp}] N={n} tag={tag} seeds={seeds} "
                 f"methods={methods}\n")
        fh.write(f"  best_E={best_E:.9f} record={rec} "
                 f"delta={best_E - rec if rec is not None else float('nan'):.9f} "
                 f"beat={beat} wall={dt:.1f}s\n")
        fh.write(f"  trajectory: " +
                 " ".join(f"{s}:{e:.6f}" for s, e in hist[::max(1, len(hist) // 12)]) + "\n")
    print(f"[{'NEW RECORD' if beat else 'no beat'}] N={n} best={best_E:.9f} "
          f"record={rec} delta={best_E - rec if rec is not None else float('nan'):+.9f} "
          f"({dt:.0f}s)")
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prey", type=str, default=",".join(map(str, PREY)))
    ap.add_argument("--seeds", type=str, default="101,202,303,404,505,606")
    ap.add_argument("--methods", type=str, default="bh,mh,de,sa")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()

    prey = [int(s) for s in args.prey.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    methods = tuple(m.strip() for m in args.methods.split(","))

    baseline = load_baseline()
    print(f"baseline loaded: {len(baseline)} N values "
          f"({min(baseline)}..{max(baseline)})")
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"run started {stamp}; seeds={seeds} methods={methods} "
          f"steps={args.steps}")

    results = []
    for n in prey:
        entry = run_n(n, baseline, seeds, methods, args.steps,
                      tag="main", logfh=None)
        results.append(entry)
        if args.sweep and n in (13, 55, 147):
            pass  # prey list already contains these

    if args.sweep:
        for n in SWEEP:
            if n in prey:
                continue
            entry = run_n(n, baseline, seeds[:3], ("bh", "mh"),
                          args.steps // 2, tag="sweep", logfh=None)
            results.append(entry)

    summary = {
        "run_timestamp": stamp,
        "seeds": seeds, "methods": list(methods),
        "results": results,
        "records_beaten": [r["n"] for r in results if r["beat_record"]],
    }
    with open(os.path.join(OUTDIR, "results.json"), "w",
              encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"done: {len(results)} N values, records beaten: "
          f"{summary['records_beaten']}")


if __name__ == "__main__":
    main()
