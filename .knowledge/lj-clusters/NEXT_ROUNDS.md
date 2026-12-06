# Next-round plans for LJ cluster record hunt (Challenge #117)

Prepared 2026-12-06 from literature + GitHub survey. Context: cycle 1-2
exhausted Cartesian-kick portfolio (record-seeded BH/MH converges back to
record; unbiased portfolio stays 4-7 eps above). To beat records on the
deceptive sizes (38, 75-77, 98, 102-104) we must seed from *exotic motif
families* or use a fundamentally different search representation.

## Plan A — Tensor-Train (TT) decomposition global optimization [NEW METHOD, 2026]
- Source: Sozykin, Rybin, Chertkov et al., "Global Optimization of Atomic
  Clusters via Physically-Constrained Tensor Train Decomposition",
  arXiv:2601.18592 (Jan 2026), DOI 10.1103/sv5r-mryz; Skolkovo.
- Idea: represent the 3N-dim PES in low-rank TT format; algebraic TTOpt
  (max-volume sampling) + probabilistic PROTES (generative sampling) +
  physically-constrained encoding (pair-distance bounds baked into
  discretization); single-shot L-BFGS-B refinement.
- Proven: 100% success on LJ <= 26; LJ38 33% SR (vs 16% unconstrained);
  LJ45 33% with constrained encoding only. Scales past 45 atoms untested.
- Why it can beat records: TT coordinates are NOT Cartesian kicks — the
  search lives in a compressed, constraint-respecting manifold; directly
  attacks the funnel-narrowness problem that killed our BH portfolio.
- Effort: port their encoding scheme (~2 days), test on N=38 first
  (double-funnel benchmark they already validated), then N=75-77.
- Risk: N>45 scaling unproven; our prey are all >= 38 except 38 itself.

## Plan B — GNN / generative structure prediction for seed generation
- Idea: train a graph neural network (or diffusion model) on the full
  Cambridge Cluster Database / Doye table (N<=150 structures) to *generate*
  candidate configurations; feed generated seeds into our LBFGS+BH pipeline.
- Key: the model can interpolate motif families never sampled by Cartesian
  kicks — multi-decahedral, anti-Mackay, fcc fragments — exactly the
  "exotic families" our exclusion analysis flagged as the only viable gap.
- Precedent: crystal-structure GNNs (MACE-style, GNoME-style) already beat
  classical CSP; for LJ the dataset is tiny and clean (hundreds of labeled
  minima), so a modest GNN is feasible on local RTX 5070.
- Effort: dataset assembly (~1 day, Doye table xyz already in repo) +
  small MPNN training (~1 day). Highest novelty, moderate risk.

## Plan C — Structure-preserving genetic operators on motif cores
- Idea: GA where crossover/mutation never destroys the *structural core*
  (decahedral / icosahedral / fcc seed shells): mutate only surface atoms,
  swap partial shell motifs between parents, keep Marks-dec / Mackay frames
  as immutable genes. Local search = our existing LBFGS.
- Rationale: our perturb-and-rerelax test showed records are robust to
  small kicks; the gap must be found by *large-scale motif recombination*,
  which Cartesian BH cannot express.
- Precedent: classic GA LJ work (Deaven-Ho, Wales-Doye 1997 era) used
  cut-and-splice; modern variant = motif-aware cut-and-splice.
- Effort: lowest (~1 day, reuses existing optimizer core); weakest novelty
  but most likely to actually run this cycle.

## Recommended order for next-next round: A (highest ceiling) → B (novelty)
→ C (fallback). All three must pass the same gate: independent validator
recompute + strict margin > 1e-6 vs Doye record before claiming a beat.
