# Attempt 001 — knabe-design-space grid search (draft)

- **Attempt:** 001 · **Date:** 2026-12-06 · **Kind:** draft · **Parent:** none
- **Project:** gap-hunters challenge #126 — computer-assisted AKLT spectral gap theorem
- **Stage:** autoresearch run (cycle 1, batch 1 of 1 authorized attempt)

## Hypothesis

A separating Knabe-type gate exists in the threshold family
γ(N; γ_inf, c, α) = γ_inf·(1 − c/N^α) at laptop-accessible sizes, once the
design axes (cluster geometry, boundary-bond weight w) are searched — i.e. some
grid point (γ_inf, c, α) passes every square-AKLT run and fails every
spin-1/2 Heisenberg run.

Grounding: INSIGHTS.md Section A (criterion skeleton — Knabe reduction is a
theorem, verification is certified numerics) and Section B (separation
obstruction — raw γ(N) = γ_inf(1 − c/N) cannot separate; separation must come
from criterion design). Source: brainstorm log
`docs/discussion/2026-12-06-0230-brainstorm-ideas-log.md`.

## Expected evidence

- **Confirms:** ≥1 grid point with `separating: true` in the gate grid, with
  min square margin > 0 and max Heisenberg margin < 0, enclosures
  residual-certified (residuals < 1e-8).
- **Kills:** no separating candidate after the full grid → the exclusion
  frontier (which (γ_inf, c, α) regions are excluded and where the boundary
  sits) is the honest negative result; the kill criterion in topics.md fires.

## Plan (what will be computed)

1. Square AKLT, w = 1.0, N ∈ {4, 6, 8, 9, 10, 12} — open case.
2. Boundary-weight probe, w ∈ {0.8, 0.9, 1.1, 1.2}, N ∈ {6, 8, 9, 10}.
3. Honeycomb calibration, N ∈ {6, 12} — settled case (sanity floor).
4. Negative control: spin-1/2 Heisenberg PBC chain, N ∈ {8, 10, 12, 14} —
   must fail any separating gate.
5. Gate grid: γ_inf ∈ {0.02..0.9} × c ∈ {0.2..0.8} × α ∈ {1, 1.5, 2}
   (96 points), scored by the acceptance gate in topics.md.

## Protocol notes

- Scored run: `python knabe_design_search.py` under the fallback validator
  environment (manifest: research/validator/manifest.json, validator
  "ed-knabe-design", CPU certified enclosures, no docker).
- Wall-clock budget: time_limit_seconds = 1800 per scored run (STATE.md).
- Engine integrity pre-verified by the validator gate: bond-operator spectrum,
  single-bond Sz=0 block, kron-embedded independent construction
  (verify_engine.py), symmetry assertion on every built matrix.

## Outcome (recorded 2026-12-06, ~05:00)

**Scored run hit the 1800 s wall-clock limit** — the two N=12 shift-invert
decompositions (square 3x4 cluster, dim ~90k; honeycomb N=12) exceeded the
budget on this laptop and the process was stopped per protocol rule 5
(crashes/timeouts are recorded, never silently retried). The recorded data is
the complete quick-mode subset: square N ∈ {4,6,8,9,10}, w-probes
{0.8,0.9,1.1,1.2} × N ∈ {6,8,9,10}, honeycomb N=6, Heisenberg
{8,10,12,14} — which covers every **binding constraint** of the gate.

**Strict acceptance gate (topics.md): 0 separating candidates.** And this is
not a search failure — it is a provable impossibility for the whole monotone
family γ(N) = γ_inf(1 − c/N^α):

- Killing the Heisenberg negative control requires γ(8) > 0.522674
  (binding run: N=8, largest certified gap).
- Passing the square AKLT runs requires γ(10) < 0.390096
  (binding run: N=10, smallest certified gap).
- γ is increasing in N, so γ(10) ≥ γ(8) > 0.5227 > 0.3901 — contradiction.
  Verified by dense sweep: 672 family points, 0 separating.

The engine's own `separating` flag (12 candidates) used the weaker
"some Heisenberg run fails" reading; the strict confirmed gate requires
*every* Heisenberg run to fail. The scorer caught the discrepancy — that
divergence is itself a lesson (the gate definition must be enforced by the
validator, not trusted in the search script).

**Honest negative result (kill criterion fired).** The threshold family
cannot separate gapped square AKLT from gapless Heisenberg at laptop sizes;
separation must come from criterion structure beyond a raw-gap threshold
(weights/geometry/boundary terms enter the *criterion*, not just the threshold
curve). The w-probe did show boundary weighting moves finite-size gaps
monotonically (w=1.2 raises N=10 gap 0.390→0.468), a publishable side result.

**Wall-clock lesson:** N=12 sparse factorizations are the budget bottleneck;
any follow-up batch must either time-box N=12 out or use a cheaper eigensolver
budget.
