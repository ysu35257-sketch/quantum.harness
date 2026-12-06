# contract-cheaper — survey notes (challenge #127)

Survey date: 2026-12-06. Question: what are the published best-known
contraction costs on the canonical benchmark instances, and are they beatable?

## 1. Sycamore-53 m=20 (the flagship instance)

**Published records (time complexity Tc, big-batch sampling setting):**

- Pan, Tong, Yuan (arXiv:2111.03011, "Solving the sampling problem of the
  Sycamore quantum supremacy circuits"): overall Tc = **3.489e18** across
  2^16 sub-tasks (head 2.3816e13 + tail 2.9425e13 per sub-task), space
  complexity 2^30, 512 V100 GPUs, ~15 h. Slicing: 6 head + 7 tail + 16
  interface edges; rank-one approximation on 21 companion edges (fidelity
  0.9565). This is the record for the *sampling* problem at stated fidelity.
- 2025 follow-up (Shanghai AI Lab + USTC, NSR 2025 Q3): Sycamore-53 m=20
  simulated on 1432 A100 GPUs via slicing + top-k post-selection (XEB
  objective). Different objective (approximate XEB, not exact sampling) —
  not directly comparable on Tc; note as a separate record line.

**Matched-budget tree-quality records (log2 FLOPs, tc):**

- cotengra hyper-optimizer (cotengra docs + Gray–Kourtis): sycamore_53_20_0
  tc ≈ 66.03 (matched 90 s single-thread protocol).
- **OMECO (GiggleLiu, onlybits.org — Rust TreeSA from
  OMEinsumContractionOrders): sycamore_53_20_0 tc = 59.91, beating cotengra
  (66.03) and Julia TreeSA (64.49) on matched budgets.** Also wins on
  surfacecode_d21 (47.40 vs 54.03), ksg (36.96 vs 69.04, ~32 bits),
  qft_27 (29.61 vs 31.45); loses only on dbn_13 (29.00 vs 28.03).
  Serialized trees published — external verification possible.
- Local-refinement paper (INSPIRE 3149952 / arXiv): NNI refinement appended
  to cotengra-hyper gives +0.30 bits (1.23x) at n=53 on the Sycamore hardware
  graph; monotone gains on full-depth random circuits (0.07 bits at m=4 →
  0.92 bits at m=12). Serialized trees + portable executor shipped.

**Assessment:** the beatable bar for sycamore_53_20_0 under matched-budget
tree-quality conventions is **tc = 59.91** (OMECO). Gains available from
(i) deeper NNI/refinement stages (published +0.3–0.9 bits locally),
(ii) symmetry exploitation (Sycamore graph structure), (iii) slicing-tree
co-optimization under memory budgets. The full-sampling Tc record (3.489e18)
is a different, much harder objective — out of scope for a laptop loop.

## 2. Hyper-optimizer benchmark suite (Gray–Kourtis 2002.01935, Quantum 5, 410 (2021))

Hyper-optimization (method + parameters tuned during path finding) found
paths orders of magnitude better than established approaches; >10,000x
speed-up estimated for Sycamore classical simulation. cotengra is the
open-source descendant; its benchmark suite (including Sycamore-style
random circuits) is the standard instance set. OMECO's matched-budget
comparison (above) is the freshest head-to-head: TreeSA-family beats
cotengra on 4/5 instances.

## 3. 3D lattice partition functions / approximate contraction

Gray–Chan, PRX 14, 011009 (2024): hyper-optimized *approximate* contraction
via bond compression on arbitrary graphs; demonstrated on frustrated 3D
lattice partition functions, dimer counting on random regular graphs, and
hardness-transition random tensor networks (thousands of tensors). Relevant
when the loop wants approximate-contraction instances; exact-cost oracle
still applies per tree.

## 4. Verification tooling landscape (for the validator stage)

- cotengra (pip): exact integer cost oracle, contraction_tree(opt) →
  tree.contraction_cost(); slicing-aware. The de-facto standard.
- OMECO / OMEinsumContractionOrders (TreeSA): Julia/Rust; published serialized
  trees for external verification.
- opt_einsum: legacy cost accounting (2x convention difference vs
  multiplication-only counting — must be stated explicitly!).
- Independent checker: ~50-line exact-integer recomputation from the tree
  data structure (per challenge spec); negative control = reproduce
  published trees' costs.

## 5. Key open items for the run stage

- Pin cost conventions FIRST (multiplications-only vs mul+add; log2 vs raw
  FLOPs; per-sub-task vs aggregate under slicing). OMECO vs cotengra
  comparisons are only meaningful under matched conventions.
- Instance shortlist: sycamore_53_20_0 (target: beat 59.91 tc), surfacecode_d21
  (47.40), ksg (36.96), qft_27 (29.61) — all with published trees available
  for negative control. dbn_13 excluded (OMECO loses there; cotengra 28.03
  is the bar and it is a treewidth-backend artifact).
- Attack directions with published evidence of headroom: NNI refinement
  stages (+0.3 bits at n=53), symmetry exploitation, slicing-tree
  co-optimization, portfolio (TreeSA + cotengra seeds + refinement).
