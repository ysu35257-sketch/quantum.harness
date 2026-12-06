# Prototype difficulty assessment — Plans A & B

Date: 2026-12-06 19:30
Target: LJ38 record E = -173.928427

## Plan A: TT / physically-constrained optimizer
- Prototype: constrained gradient descent + BH kicks (simplified TT)
- Result: best gap = 16.86 (E = -157.07), success rate 0/10
- Assessment: **HARD** — naive constrained optimization cannot find LJ38
  from random init. The real TT method (arXiv:2601.18592) uses full TT-PES
  decomposition with max-volume sampling + generative sampling, which is
  far more sophisticated. Port effort: HIGH (need to implement TT-PES
  representation, TTOpt, PROTES, physically-constrained encoding).
- Verdict: feasible but requires 2-3 days of careful implementation.
  The paper's own results (33% SR on LJ38) suggest it CAN work, but
  only with the full machinery, not a simplified version.

## Plan B: GNN seed generation
- Prototype: simple MLP (placeholder MPNN) trained on 8 record structures
- Result: MPNN seeds reach E = -170.87 (gap = 3.06), vs random init
  best E = -150.01 (gap = 23.92). Improvement = 20.86.
- Assessment: **MODERATE** — GNN seeds are dramatically better than random
  (20.86 improvement), but still 3.06 away from record. Training loss
  stuck at 11.107 (MLP can't learn N→coords mapping from 8 samples).
  With more data (full Doye table N≤150, ~150 structures) + proper MPNN
  architecture (graph structure, message passing), this could close
  the remaining gap.
- Verdict: most promising for next round. Key bottlenecks:
  1. Need full Doye dataset (fetch all N≤150 xyz from Doye's site)
  2. Need proper MPNN (PyTorch Geometric or manual graph NN)
  3. Need torch (not installed; pip install torch needed)

## Recommendation for next automation cycle
- Primary: Plan B (GNN seeds) — highest ROI, moderate effort
- Secondary: Plan A (TT) — high ceiling but high effort, defer if B stalls
- Both must pass: independent validator + strict margin > 1e-6 vs record
