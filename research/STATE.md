# Autoresearch State

- stage: db               # topics | db | validator | run | done
- topic: sycamore-tc-beat  # beat OMECO's tc 59.91 on sycamore_53_20_0 (survey-chosen)
- batch_size: 10           # attempts per cycle
- time_limit_seconds: 1800  # hard wall-clock limit per scored run
- authorized_attempts: 0   # attempts the loop may run without user review
- next_attempt: 001        # next .worktrees/attempt-NNN number
- next_cycle: 1           # next reflection cycle number
- gates:
  - survey_gate: passed 2026-12-06
- validator_env: fallback  # no docker; exact-integer cost self-tests on CPU
- overrides:
  - 2026-12-06: unattended automation run; challenge #127 pre-selected by
    user; instance shortlist and conventions fixed in survey (NOTES.md).

## Notes

- Survey artifacts: .knowledge/contract-cheaper/{references.bib,INDEX.md,NOTES.md}.
- Published bar (matched-budget tree quality): sycamore_53_20_0 tc = 59.91
  (OMECO); surfacecode_d21 47.40; ksg 36.96; qft_27 29.61. All four have
  published trees → negative control available.
- Cost conventions MUST be pinned before any comparison: multiplications-only
  vs mul+add (opt_einsum 2x), log2 vs raw FLOPs, per-sub-task vs aggregate
  under slicing. OMECO/cotengra matched-budget protocol = 90 s single-thread.
- Kill criterion (draft): if the tournament cannot beat the published bar on
  ANY shortlisted instance after exhausting NNI-refinement + portfolio +
  symmetry directions, record the provable exclusion region (parameter ranges
  where no tree in the searched family beats the bar) as the deliverable —
  negative results ship with the same rigor (lesson from #126).
- Next stage (db): build benchmark harness reproducing published costs with
  cotengra/OMECO where installable; then validator (independent ~50-line
  exact-integer cost checker + negative-control self-tests).

---

# Challenge #117 (Track 5, lj-bounty-117) — parallel state

- topic: challenge-117-lj-bounty  # beat a Doye-table LJ cluster record
- prey: 38, 75, 76, 77, 98, 102, 103, 104  # deceptive sizes (narrow funnels)
- baseline: .knowledge/lj-clusters/{BASELINE.md,doye_records.json} (external)
- code: tracks/lj/solutions/lj-bounty-117/ (from scratch)
- stage: done               # topics -> db -> validator -> run -> done
- records_beaten: 0  # negative result; exclusion region delivered
- outcome: portfolio (BH/MH/SA/DE x 8 seeds x 350 steps) +
  campaign v2 (record-seeded rsBH x2 scales + bigkick + rsMH,
  6 seeds x 3 methods x 60 steps, 192 runs) — every run converged back
  onto the record itself (best - record <= 5e-7 eps << 1e-6 margin).
  Record robustness: perturb-and-rerelax tests (1-10% kicks) all relax
  back to the record or to HIGHER minima — no lower minimum found in the
  explored neighbourhood. See tracks/lj/results/lj-bounty/{report.html,
  report.json} and exclusion_analysis.json.

---

# Challenge #117 — Track 5 cycle 7 (2026-12-06 20:00): five improvement paths

- stage: run               # five paths executed this cycle
- overrides:
  - 2026-12-06: unattended automation run; all five improvement paths
    executed in ROI order: (1) GNN seed + BH relay, (2) energy-weighted
    loss, (3) motif-conditioned seeds, (4) full Doye N<=150 dataset,
    (5) active-learning loop x3 rounds. torch 2.15.0+cpu installed into
    .venv. Doye LJ.tar (156 structures) fetched -> .knowledge/lj-clusters/
    doye_full/ (148 records verified, 0 mismatches).
- code (new this cycle): build_dataset.py, gnnp_model.py (MPNN, energy
  loss, motif conditioning), gnn_campaign.py (BH relay + active learning),
  smoke_test.py — all under tracks/lj/solutions/lj-bounty-117/.
- kill criterion unchanged: if no record beaten after all five paths,
  record exclusion region (GNN-seed+BH covered neighbourhood) as deliverable.
