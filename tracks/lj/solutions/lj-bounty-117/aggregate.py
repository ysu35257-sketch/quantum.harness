"""Aggregate all campaign artifacts into the final results.json for the
four-section report. Merges: main portfolio runs (run_main_*.json),
campaign v2 (record-seeded/bigkick/MH), and exclusion analysis."""
import argparse
import datetime as dt
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
KB = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..",
                                  ".knowledge", "lj-clusters"))
MARGIN = 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(RES, "results.json"))
    args = ap.parse_args()
    records = {int(k): v for k, v in
               json.load(open(os.path.join(KB, "doye_records.json"))).items()}

    entries = {}  # n -> list of run dicts
    # main portfolio runs
    for f in glob.glob(os.path.join(RES, "run_main_*.json")):
        d = json.load(open(f))
        entries.setdefault(d["n"], []).append({
            "tag": "main_portfolio", "timestamp": d["timestamp"],
            "seeds": d["seeds"], "methods": d["methods"],
            "best_energy": d["best_energy"], "wall_seconds": d["wall_seconds"],
            "per_run": d["per_run"]})
    # campaign v2
    for f in sorted(glob.glob(os.path.join(RES, "campaign_v2_*.json"))):
        d = json.load(open(f))
        for n, per in d["per_n"].items():
            entries.setdefault(int(n), []).append({
                "tag": f"campaign_v2_{d['timestamp']}",
                "timestamp": d["timestamp"],
                "seeds": d["seeds"], "steps": d["steps"],
                "methods": ["rsBH", "bigkick", "rsMH"],
                "best_energy": per["best_found"],
                "wall_seconds": d["wall_seconds"],
                "by_method": per["by_method"]})

    results = []
    for n, runs in sorted(entries.items()):
        best = min(r["best_energy"] for r in runs)
        rec = records[n]
        results.append({
            "n": n, "record": rec, "best_energy": best,
            "delta_vs_record": best - rec,
            "beat_record": best < rec - MARGIN,
            "runs": runs,
        })
    beaten = [r for r in results if r["beat_record"]]
    out = {
        "run_timestamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "margin": MARGIN,
        "records_beaten": len(beaten),
        "results": results,
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"aggregated {len(results)} N values -> {args.out}; "
          f"beaten: {[r['n'] for r in beaten]}")


if __name__ == "__main__":
    main()
