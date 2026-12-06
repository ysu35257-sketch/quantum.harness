# LJ Clusters Knowledge Index (Challenge #117)

## Files

| File | Content |
|---|---|
| `BASELINE.md` | Record table (Doye, N=2..150) + literature cross-checks + hunting strategy |
| `references.bib` | Bibliography: Doye table, CCD, Leary&Doye 1999, Doye&Wales 1997, Northby 1987, Hartke 2016, JGO 2025 bounds |
| `NOTES.md` | Survey notes + method plan + unattended-run overrides |
| `doye_tables.150.html` | Raw fetched record table (2026-12-06) |
| `doye_records.json` | Machine-readable record table (149 entries) |

## Key numbers (records, ε units)

- N=38: −173.928427 (fcc truncated octahedron) — deceptive size
- N=75: −397.492331, N=76: −402.894866, N=77: −409.083517 (Marks decahedra)
- N=98: −543.665361 (T_d tetrahedron; found only in 1999)
- N=102: −569.363652, N=103: −575.766131, N=104: −582.086642 (Marks decahedra)
- N=55: −279.248470, N=147: −876.461207 (Mackay icosahedra, easy sizes)

## Code

`tracks/lj/solutions/lj-bounty-117/` — from-scratch solver:
`ljcore.py` (energy+analytic gradient+L-BFGS), `structures.py` (seed
generators), `optimizers.py` (BH/MH/DE/SA + multiprocessing portfolio),
`validate.py` (independent pure-Python recompute), `run_bounty.py` (driver).
