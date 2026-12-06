# LJ Cluster Record Baseline (Challenge #117)

**Fetch date:** 2026-12-06 · **Fetched by:** unattended automation run (Track 5, lj-bounty-117)

## Primary source (record table)

- **Doye table (putative global minima, N = 2..150):**
  https://doye.chem.ox.ac.uk/jon/structures/LJ/tables.150.html
  - Parsed locally (HTML → JSON, 149 entries, N=2..150 complete, no missing N).
  - Local artifact: `.knowledge/lj-clusters/doye_tables.150.html` (raw) and
    `doye_records.json` (machine-readable).
  - Energy unit: pair well depth ε (reduced LJ, E = 4Σ(r^-12 − r^-6)).
- **Mirror (Cambridge Cluster Database, Wales group):**
  https://www-wales.ch.cam.ac.uk/~wales/CCD/jon/structures/LJ/tables.html
  - Cross-check only; identical energies for overlapping entries.

## Record table (selected entries, full table in doye_records.json)

| N | Energy (ε) | Structure / PG | First reported |
|---|---|---|---|
| 38 | −173.928427 | fcc truncated octahedron, O_h | Gomez/Pillardy/Doye1 |
| 75 | −397.492331 | Marks decahedron, D5h | Doye1 |
| 76 | −402.894866 | Cs (note: alternative icosahedral entry −402.384580, Xue) | Doye1 |
| 77 | −409.083517 | C2v | Doye1 |
| 98 | −543.665361 | tetrahedral T_d | Leary2 (1999, was −543.642957 before) |
| 102 | −569.363652 | Marks decahedron, C2v | Doye2 |
| 103 | −575.766131 | Cs | Doye2 |
| 104 | −582.086642 | C2v | Doye2 |
| 147 | −876.461207 | Mackay icosahedron, Ih | Northby |

## Literature cross-checks (record stability)

- Leary & Doye, Phys. Rev. E 60, 6320 (1999): LJ98 tetrahedral GM
  −543.665361, 0.022404 lower than previous putative GM → N=98 record was
  broken in 1999; since then no further improvement found in literature.
  https://arxiv.org/html/cond-mat/9908165
- Hartke and coworkers (J. Global Optimization, "Conquering the hard cases
  of Lennard-Jones clusters with simple recipes", 2016): the deceptive
  sizes are exactly {38, 75–77, 98, 102–104}; all other N<150 GMs are
  Mackay-icosahedron-based and "easy".
  https://www.sciencedirect.com/science/article/pii/S2210271X1630384X
- Deterministic global optimization (J. Global Optimization 2025,
  "New bounds and formulations..."): only exact solutions for N≤6; the
  putative GMs for N≥7 remain unproven. Confirms: records are putative, no
  proof, so a strictly lower energy would be a genuine new record.
  https://link.springer.com/content/pdf/10.1007/s10898-025-01476-7.pdf

## Hunting strategy (derived from the above)

1. **Primary prey:** the deceptive sizes N ∈ {38, 75, 76, 77, 98, 102, 103, 104}
   — historically improved, narrow funnels, most likely to hide a lower minimum.
2. **Secondary sweep:** a broad set of other N (including magic icosahedral
   sizes 55, 147) as validation that the optimizer reproduces known records,
   plus any N where the record funnel is unusually narrow.
3. A new record must be **strictly below** the Doye value by more than
   numerical noise (we use ≥ 1e-6 ε margin in reporting, verified by an
   independent recompute script).
