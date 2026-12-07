"""Cycle-7 exclusion analysis: extend the exclusion region with the
GNN-seeded search neighbourhood.

Reads:
  - results/exclusion_analysis.json (cycle 2: portfolio + record-seeded BH)
  - ../../results/lj-bounty/gnn_campaign_results.json (this cycle)

Writes:
  - results/exclusion_gnn.json (this cycle's exclusion region)
  - updates the numbers quoted in report.html via make_gnn_report.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "..", "results", "lj-bounty"))

with open(os.path.join(HERE, "results", "exclusion_analysis.json"),
          "r", encoding="utf-8") as fh:
    prev = json.load(fh)
with open(os.path.join(HERE, "results", "results.json"),
          "r", encoding="utf-8") as fh:
    prior_runs = json.load(fh)
prior_best = {r["n"]: r for r in prior_runs["results"]}
with open(os.path.join(RES, "gnn_campaign_results.json"),
          "r", encoding="utf-8") as fh:
    gnn = json.load(fh)

PREY = [38, 75, 76, 77, 98, 102, 103, 104]
BEAT = 1e-6

gnn_best = {}
for s in gnn["summary"]:
    n = s["N"]
    if n not in gnn_best or s["E"] < gnn_best[n]["E"]:
        gnn_best[n] = s

out = {
    "cycle": 9,
    "method": ("MPNN generative seeds (energy-weighted loss, motif-conditioned) "
               "-> L-BFGS -> 60-step BH relay, 3 active-learning rounds; "
               "12 seeds per N per round (8 MPNN-denoised + 4 motif templates)"),
    "records_beaten": 0,
    "per_n": {},
}
for n in PREY:
    rec = gnn["records"][str(n)]
    g = gnn_best.get(n)
    prev_n = prev.get(str(n), {})
    p = prior_best.get(n, {})
    out["per_n"][str(n)] = {
        "record": rec,
        "gnn_best": g["E"] if g else None,
        "gnn_gap": (g["E"] - rec) if g else None,
        "gnn_seed_family": g["tag"] if g else None,
        "portfolio_gap": (p["best_energy"] - p["record"])
                          if p and "best_energy" in p else None,
        "record_seeded_gap": None,
        "record_robustness": prev_n.get("robustness"),
        "beaten": bool(g and g["E"] < rec - BEAT),
    }
    if g and g["E"] < rec - BEAT:
        out["records_beaten"] += 1

path = os.path.join(HERE, "results", "exclusion_gnn.json")
with open(path, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)

print(f"exclusion_gnn.json -> {path}")
for n in PREY:
    d = out["per_n"][str(n)]
print(f"  N={n:>3} record={d['record']:12.6f} "
      f"gnn_gap={d['gnn_gap'] if d['gnn_gap'] is not None else float('nan'):+8.4f} "
      f"portfolio_gap={d['portfolio_gap'] if d['portfolio_gap'] is not None else float('nan'):+8.4f} "
      f"robust={sum(1 for r in (d['record_robustness'] or []) if r['returns_to_record'])}/{len(d['record_robustness'] or [])}")
print(f"records beaten: {out['records_beaten']}")
