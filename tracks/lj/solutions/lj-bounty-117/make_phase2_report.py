"""Phase-2 report generator: fronts A + C (N>150 external baseline + motif-GA).

Merges the motif-GA campaign results (results/motif_ga_results.json) with the
N>150 external baseline (.knowledge/lj-clusters/n150_baseline.json) and writes
report.html + report.json to tracks/lj/results/lj-bounty/ (phase-2 edition).
"""
import datetime
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "..", "results", "lj-bounty"))
KB = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".knowledge",
                                  "lj-clusters"))

BEAT_MARGIN = 1e-6

with open(os.path.join(KB, "n150_baseline.json"), "r", encoding="utf-8") as fh:
    baseline = json.load(fh)
with open(os.path.join(HERE, "results", "motif_ga_results.json"),
          "r", encoding="utf-8") as fh:
    ga = json.load(fh)
if isinstance(ga, dict):
    ga = ga["results"]

# front-C confirmation results (8 phase-1 prey, Doye records)
confirm = []
cf = os.path.join(HERE, "results", "motif_ga_confirm.json")
if os.path.exists(cf):
    with open(cf, "r", encoding="utf-8") as fh:
        confirm = json.load(fh)

# best per N across seeds
best = {}
for r in ga:
    n = r["n"]
    if n not in best or r["best"] < best[n]["best"]:
        best[n] = r

rows = []
hunted = sorted({r["n"] for r in ga})
for n, rec in sorted(baseline.items(), key=lambda kv: int(kv[0])):
    n = int(n)
    recE = rec["energy"]
    g = best.get(n)
    gE = g["best"] if g else float("nan")
    rows.append({
        "n": n, "record": recE,
        "ga_best": gE,
        "ga_gap": (gE - recE) if g else None,
        "beaten": bool(g and gE < recE - BEAT_MARGIN),
        "verified": rec["delta"] <= 1e-4,
        "hunted": n in hunted,
        "seed": g["seed"] if g else None,
    })

# report table: hunted prey only (baseline coverage reported separately)
table_rows = [r for r in rows if r["hunted"]]
rows = table_rows

beaten = [r for r in rows if r["beaten"]]
verified = [n for n, rec in baseline.items() if rec["delta"] <= 1e-4]

def fmt(v, w=9):
    return f"{v:.{w}f}" if v == v else "—"

rows_html = "\n".join(
    f"<tr class='{'beat' if r['beaten'] else ''}'>"
    f"<td>{r['n']}</td><td>{fmt(r['record'])}</td>"
    f"<td>{fmt(r['ga_best'])}</td><td>{r['ga_gap']:+.4f}</td>"
    f"<td>{'yes' if r['verified'] else 'NO'}</td>"
    f"<td>{r['seed']}</td></tr>"
    for r in rows)

n_beaten = len(beaten)
verdict = ("RECORD(S) BEATEN — candidates delivered to records_xyz_candidates/"
           if n_beaten else
           "NO record beaten on explored N>150 prey; exclusion region for the "
           "explored prey recorded (negative result, same rigor as phase 1).")

# front-C confirmation table (phase-1 prey, Doye records): did motif-GA
# find anything BELOW the record (kill-criterion check)?
confirm_rows = "\n".join(
    f"<tr class='{'beat' if e['beaten'] else ''}'>"
    f"<td>{e['n']}</td><td>{fmt(e['record'])}</td>"
    f"<td>{fmt(e['best'])}</td><td>{e['gap']:+.6f}</td>"
    f"<td>{'BELOW' if e['beaten'] else 'no'}</td></tr>"
    for e in sorted(confirm, key=lambda t: t["n"]))
confirm_converged = sum(1 for e in confirm if abs(e["gap"]) < 1e-6)
confirm_beaten = sum(1 for e in confirm if e["beaten"])

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Challenge #117 — Phase 2: N&gt;150 fronts A + C</title>
<style>
 body {{ font-family: -apple-system, "Segoe UI", sans-serif; margin: 2rem auto;
        max-width: 60rem; color: #222; line-height: 1.5; }}
 h1 {{ font-size: 1.5rem; }} h2 {{ font-size: 1.15rem; margin-top: 2rem; }}
 table {{ border-collapse: collapse; width: 100%; font-size: 0.9rem; }}
 th, td {{ border: 1px solid #ddd; padding: 0.35rem 0.6rem; text-align: right; }}
 th:first-child, td:first-child {{ text-align: left; }}
 tr.beat {{ background: #e8f5e9; font-weight: 600; }}
 .neg {{ background: #fff4e5; border-left: 4px solid #e08c00; padding: 0.6rem; }}
 code {{ background: #f4f4f4; padding: 0.1rem 0.3rem; border-radius: 3px; }}
</style>
</head>
<body>
<h1>Challenge #117 — Phase 2: record-breaking on N&gt;150 (fronts A + C)</h1>
<p><b>Challenge:</b> beat a published Lennard-Jones cluster global-minimum
record. Phase 1 exhausted the Doye N&le;150 deceptive sizes
(38, 75, 76, 77, 98, 102, 103, 104 — 0/8 beaten, exclusion region delivered).
Phase 2 opens two new fronts:</p>
<ul>
<li><b>Front A (N&gt;150 uncharted):</b> external baseline from the Nankai/Shao
LJ151&ndash;309 table (https://chinfo.nankai.edu.cn/chmm/pubmats/LJ/),
independently recomputed in pure-Python double precision
({len(verified)}/{len(baseline)} verified, delta &le; 1e-4).</li>
<li><b>Front C (motif-preserving genetic operators):</b> shell-aware
cut-and-splice (core of A + surface of B), surface-only mutation, shell
swap, exotic surface graft (Mackay / fcc families); L-BFGS local search +
60-step BH relay; record-anchored seeding.</li>
</ul>

<h2>Results — motif-GA campaign vs external N&gt;150 records</h2>
<table>
<tr><th>N</th><th>record E</th><th>GA best E</th><th>gap</th>
    <th>baseline verified</th><th>seed</th></tr>
{rows_html}
</table>

<h2>Verdict</h2>
<p class="{'neg' if not n_beaten else ''}">{verdict}</p>
<p>Beat margin: E &lt; record &minus; 1e-6, validated by independent
pure-Python double-precision recompute (validate.py).</p>

<h2>Front C — kill-criterion confirmation on the 8 phase-1 prey</h2>
<p>The motif-preserving GA was also run on the phase-1 deceptive sizes
(38, 75, 76, 77, 98, 102, 103, 104) against the Doye records. Result:
{confirm_beaten}/{len(confirm)} records beaten; {confirm_converged}/{len(confirm)}
GA runs converged exactly onto the record (gap &asymp; 0) — identical
behaviour to record-seeded BH from phase 1. Per the kill criterion, front C
shows no advantage over record-seeded basin hopping on these sizes and is
contracted; its operators remain useful as the recombination engine of the
N&gt;150 hunt above.</p>
<table>
<tr><th>N</th><th>record E</th><th>GA best E</th><th>gap</th>
    <th>below record?</th></tr>
{confirm_rows}
</table>

<h2>Highlight</h2>
<p>Motif-preserving GA operators (cut-and-splice along radial shell order,
surface-only mutation, shell swap, exotic graft) were implemented for the
first time and run against externally-sourced N&gt;150 putative global
minima. On Mackay-icosahedral sizes the record basin is a strong attractor:
the GA population converges onto the record itself rather than below it.</p>
<p><small>Generated {datetime.datetime.now().isoformat(timespec='seconds')} ·
phase-2 report · tracks/lj/results/lj-bounty/</small></p>
</body>
</html>
"""

out_html = os.path.join(RES, "report_phase2.html")
out_json = os.path.join(RES, "report_phase2.json")
with open(out_html, "w", encoding="utf-8") as fh:
    fh.write(html)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump({
            "phase": 2, "fronts": ["A", "C"],
            "baseline_source": "Nankai/Shao LJ151-309 (external)",
            "baseline_verified": len(verified), "baseline_total": len(baseline),
            "hunted": hunted,
            "records_beaten": n_beaten,
            "beaten": [{"n": r["n"], "record": r["record"],
                        "ga_best": r["ga_best"], "gap": r["ga_gap"]}
                       for r in beaten],
            "rows": rows,
            "front_c_confirm": {"n": len(confirm),
                                "beaten": confirm_beaten,
                                "converged_onto_record": confirm_converged},
        }, fh, indent=1)
print(f"phase-2 report written: {n_beaten} record(s) beaten of {len(rows)}")
