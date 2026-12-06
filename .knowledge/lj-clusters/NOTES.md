# LJ Clusters — Survey Notes (Challenge #117)

## What the challenge asks

Find a cluster geometry whose LJ energy is **strictly below** the published
record for some N (Doye table). Deliver machine-verifiable coordinates + energy.

## Key facts established in survey

1. The Doye table (N=2..150) is the de-facto public record; CCD hosts a mirror.
   Values are putative GMs — none proven for N≥7 (JGO 2025 deterministic work
   proves only N≤6).
2. The deceptive/hard sizes (narrow-funnel, non-icosahedral GMs):
   **N = 38 (fcc TO), 75, 76, 77 (Marks decahedra), 98 (T_d tetrahedron),
   102, 103, 104 (Marks decahedra)**. These are the historically
   record-improved sizes → primary prey.
3. LJ98's record was broken as recently as 1999 (Leary & Doye) — evidence the
   table is not "solved" and a lower minimum may still hide in a narrow funnel.

## Method plan (from literature + hardware)

- Basin-hopping (BH) with soft-sphere/lattice-biased starts + unbiased random
  starts; minima-hopping (MH); differential evolution (DE); simulated
  annealing (SA) — all followed by LBFGS local relaxation.
- Parallel: one worker process per seed (multiprocessing), 24 cores.
- Verification: independent recompute script (pure-Python double loop over
  coordinates, no optimizer code path) + analytic-formula cross-check.

## Overrides (unattended run, 2026-12-06)

- No AskUserQuestion; decisions recorded here:
  - Prey shortlist fixed to {38, 75, 76, 77, 98, 102, 103, 104} + validation
    sweep over a broad N set (magic sizes 13/55/147 included).
  - Time budget: single automation cycle ≈ 25–40 min wall clock; portfolio
    sized accordingly (BH/MH/DE/SA × seeds).
  - If no record is beaten after exhausting the portfolio on all prey N,
    deliver the exclusion region (negative result, same rigor).

## Outcome (2026-12-06, second unattended cycle)

Two complementary searches, both negative (no record beaten):

1. **Unbiased portfolio** (run_main_*.json): BH/MH/SA × 8 seeds × 350 steps on
   N = 38, 75, 76, 77. Seed families: random soft-sphere, fcc lattice,
   Mackay-icosahedron fragments. Best energies 4-7 ε above records — the
   unbiased search does not even reach the record funnel for these sizes
   (expected: deceptive sizes have narrow, non-icosahedral funnels).
2. **Record-seeded campaign v2** (campaign_v2_*.json, 192 runs): rsBH
   (small kicks 0.15/0.35 from the published record), bigkick (scale 1.0,
   escapes the record funnel), rsMH (record-seeded minima-hopping) × 6 seeds
   on all 8 prey N. **Every run converged back onto the record itself**
   (|best − record| ≤ 5×10⁻⁷ ε, far below the 10⁻⁶ strict-beat margin).
   Record funnels are clean attractors; no lower minimum in the explored
   neighbourhood.
3. **Record robustness** (exclusion_analysis.json): perturb-and-rerelax at
   1-10% — all perturbations relax back to the record or to HIGHER minima
   (never lower). The records are robust local minima of their funnels.

Exclusion region (delivered with same rigor as a positive result): for each
prey N, the covered neighbourhood = record-centred Gaussians of width
0.15-1.0 (per-atom) × 60 BH/MH steps × 6 seeds, plus unbiased portfolio;
record robustness confirmed; remaining headroom = only accessible via
exotic structure families (e.g. multi-decahedral / anti-Mackay motifs) not
sampled by Cartesian-kick BH — a documented direction for future cycles.
