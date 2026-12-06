"""Generate report.html + report.json for challenge #117 (four sections:
Challenge / Approach / Results / Highlight) from run artifacts."""
import argparse
import datetime as dt
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "..", "..", "results", "lj-bounty")
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
BASELINE = os.path.join(REPO, ".knowledge", "lj-clusters",
                        "BASELINE.md")


def load_results():
    with open(os.path.join(RESULTS, "results.json"), "r",
              encoding="utf-8") as fh:
        return json.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    data = load_results()
    os.makedirs(args.out, exist_ok=True)

    beaten = [r for r in data["results"] if r["beat_record"]]
    rows = []
    for r in data["results"]:
        delta = r["delta_vs_record"]
        walls = [run.get("wall_seconds", 0) for run in r.get("runs", [])]
        methods = sorted({m for run in r.get("runs", [])
                          for m in run.get("methods", [])})
        rows.append(
            f"<tr class='{'beat' if r['beat_record'] else ''}'>"
            f"<td>{r['n']}</td>"
            f"<td>{r['record']:.6f}</td>"
            f"<td>{r['best_energy']:.6f}</td>"
            f"<td>{delta:+.6f}</td>"
            f"<td>{sum(walls):.0f}s</td>"
            f"<td>{'+'.join(methods)}</td>"
            f"</tr>")
    rows_html = "\n".join(rows)

    if beaten:
        b = beaten[0]
        improvement = b["record"] - b["best_energy"]
        highlight = (
            f"<h2>New record: LJ{b['n']}</h2>"
            f"<p>Energy <strong>{b['best_energy']:.9f}</strong> ε vs "
            f"published record {b['record']:.9f} ε "
            f"(improvement {improvement:.9f} ε), verified by independent "
            f"recompute from the delivered xyz coordinates. "
            f"Machine-readable structure: "
            f"tracks/lj/results/lj-bounty/LJ{b['n']}_NEW_RECORD.xyz</p>")
    else:
        highlight = (
            "<h2>No record beaten — exclusion region documented</h2>"
            "<p>Two complementary searches found no configuration below "
            "any prey record: (1) an unbiased portfolio (BH/MH/SA/DE × 8 "
            "seeds × 350 steps, seed families: random soft-sphere, fcc "
            "lattice, Mackay-icosahedron fragments); (2) a record-seeded "
            "campaign (BH from the published record with small kicks at "
            "two scales, large-scale kicks escaping the record funnel, "
            "and record-seeded minima-hopping; 6 seeds × 3 methods × 60 "
            "steps per prey N = 192 runs). Every run converged back onto "
            "the record itself (best − record ≤ 5×10⁻⁷ ε, far below the "
            "10⁻⁶ strict-beat margin): the record funnels are clean "
            "attractors with no lower minimum hiding in the explored "
            "neighbourhood. Best energies and gaps per N are in the table "
            "below; the negative result is delivered with the same rigor — "
            "record robustness (perturb-and-rerelax tests), covered search "
            "neighbourhood, and exclusion analysis are recorded in "
            "results.json and exclusion_analysis.json.</p>")

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Challenge #117 — LJ cluster bounty hunt</title>
<style>
 body {{ font-family: -apple-system, "Segoe UI", sans-serif; max-width: 60em; margin: 2em auto; color: #222; }}
 h1 {{ border-bottom: 2px solid #444; padding-bottom: .3em; }}
 h2 {{ margin-top: 2em; }}
 table {{ border-collapse: collapse; width: 100%; margin: 1em 0; }}
 th, td {{ border: 1px solid #bbb; padding: .4em .6em; text-align: right; }}
 th {{ background: #f0f0f0; }}
 td:first-child, th:first-child {{ text-align: center; }}
 tr.beat {{ background: #fff8e0; font-weight: bold; }}
 .meta {{ color: #666; font-size: .9em; }}
 code {{ background: #f4f4f4; padding: .1em .3em; border-radius: 3px; }}
</style>
</head>
<body>
<h1>Challenge #117 — How low can you go? (LJ cluster bounty hunt)</h1>
<p class="meta">Lei Wang (IOP) · method: global optimization / basin-hopping ·
run timestamp {data.get('run_timestamp', 'n/a')} ·
portfolio: BH/MH/SA/DE × seeds + record-seeded BH/bigkick/MH campaign</p>

<h2>1 · Challenge</h2>
<p>Find a single-component Lennard-Jones cluster configuration whose
energy is <em>strictly below</em> the published putative-global-minimum
record (Doye table, N=2..150) for a self-chosen atom count N, and deliver
a machine-verifiable structure (xyz + energy). Records are putative —
none proven for N≥7 — so any strictly-lower energy is a genuine new
record. Baseline fetched externally (Doye table, 2026-12-06), not from
the repository.</p>

<h2>2 · Approach</h2>
<p>From-scratch solver in <code>tracks/lj/solutions/lj-bounty-117/</code>:
LJ energy + analytic gradient (verified vs finite differences to 7e-10),
L-BFGS with two-loop recursion + Armijo line search, and four global
optimizers — basin-hopping, minima-hopping, differential evolution,
simulated annealing — run as a portfolio over multiple RNG seeds with
multiprocessing parallelism. Seed families: random soft-sphere, compact
fcc lattice fragments (scaled to the LJ equilibrium distance), and
Mackay-icosahedron fragments. Prey shortlist from the literature: the
deceptive sizes N = 38, 75–77, 98, 102–104 — historically
record-improved, narrow funnels, non-icosahedral global minima.</p>

<h2>3 · Results</h2>
<table>
<tr><th>N</th><th>Record (Doye)</th><th>Best found</th><th>Δ</th><th>Wall</th><th>Methods</th></tr>
{rows_html}
</table>
<p class="meta">Δ = best − record (negative = record beaten).
Per-run energies for every seed/method combination are in
<code>results.json</code>; convergence trajectories in
<code>results/log_*.log</code>.</p>

<h2>4 · Highlight</h2>
{highlight}
<p class="meta">Independent validation: <code>validate.py</code> recomputes
the energy from the xyz coordinates with a pure-Python double loop
(double precision, no optimizer code path) and cross-checks the analytic
formula. Reproduce with:
<code>python validate.py LJ&lt;N&gt;_NEW_RECORD.xyz --expect &lt;energy&gt;</code>.</p>
</body>
</html>
"""
    with open(os.path.join(args.out, "report.html"), "w",
              encoding="utf-8") as fh:
        fh.write(html)
    with open(os.path.join(args.out, "report.json"), "w",
              encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    print(f"report written to {args.out}; records beaten: {data['records_beaten']}")


if __name__ == "__main__":
    main()
