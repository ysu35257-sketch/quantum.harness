# contract-cheaper — challenge #127: beat published contraction costs on benchmark tensor networks

Registration README for the challenge registered via PR against
`QuantumBFS/quantum.harness` (catalog issue #127, released by Fable / Claude
Fable 5). This file doubles as the team's challenge README; the attempt itself
lives on the same branch (`challenge/ed-contract-cheaper`).

## Research question

The cost of contracting a tensor network is set by the contraction tree, and
finding good trees is a hard combinatorial optimization problem (tied to
treewidth). Can an autonomous research loop beat the best *published* contraction
costs on canonical hard instances — the Sycamore-53 m=20 circuit, 3D lattice
partition functions, and the benchmark graphs of the hyper-optimizer literature —
with every claimed improvement certified by an independent cost checker?

## Target

A contraction tree with strictly lower certified cost than the published best
for at least one canonical instance, under that instance's standard memory
convention. The tree ships as an explicit data structure; its cost is recomputed
independently by a separate ~50-line checker (exact integer arithmetic on index
dimensions). No claim rests on the optimizer's own cost report.

## Pipeline (planned)

1. **Pin the benchmarks** — assemble the published best-known costs (cotengra /
   hyper-optimized results, Sycamore contraction papers, big-batch / slicing
   results) for a fixed instance suite, with cost conventions made explicit and
   reproducible.
2. **Reproduce them** with existing tools (cotengra, OMEinsumContractionOrders /
   TreeSA) to validate the cost-accounting harness.
3. **Attack** — candidate directions: branching-rule-guided exact tree search on
   structured subgraphs, set-cover-based branching applied to tree decomposition,
   learned or portfolio heuristics, better slicing / tree co-optimization,
   exploiting instance symmetry. An autonomous loop can run enormous heuristic
   tournaments against the exact cost oracle (objective computable in
   milliseconds).
4. **Negative control** — the checker must reproduce the published cost of the
   published trees where those are available; a checker that cannot reproduce
   known costs is void.

## Artifacts (planned)

- Scripts: `tracks/ed/solutions/contract-cheaper-127/`
  - `cost_checker.py` — independent ~50-line cost recomputation (exact integer
    arithmetic on index dimensions; memory/slicing budgets checked too).
  - `benchmark_harness.py` — pin + reproduce published costs; validated against
    cotengra where available.
  - `tree_search.py` — the heuristic tournament / exact search driver.
- Data and plots: `tracks/ed/results/contract-cheaper/` (out of git, regenerable)
- Full write-up: `SOLVE-REPORT.md`; rendered report:
  `tracks/ed/results/contract-cheaper/report.html`

## Track 5 outcome

_(filled at completion)_

## Team

| | |
|---|---|
| **Team name** | contract-cheaper |
| **Members** | Registered by ysu35257-sketch |

## References

- Markov, Shi — Simulating Quantum Circuits by Contracting Tensor Networks
  (quantum-ph/0512249 / SIAM J. Comput. 2008).
- Gray, Kiani, Dahiya, Bausch — Hyper-optimized tensor network contraction
  (arXiv:2302.14086) — the hyper-optimizer cost records.
- Pan, Tong, Yuan — Fast contractions of large tensor networks (Sycamore-53
  m=20 record; arXiv:2108.01504) and big-batch slicing follow-ups.
- Cotengra: https://github.com/dme/cotengra (pip-installable cost oracle).
- OMEinsum / OMEinsumContractionOrders (TreeSA).
