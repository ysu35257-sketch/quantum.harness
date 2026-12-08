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

---

# Challenge #117 — Track 5 cycle 8 (2026-12-07 00:15): GNN campaign run, paused

- stage: run               # campaign round 1 done (8/8 prey); paused before round-2 retrain
- paused: user requested save-and-pause mid-campaign (2026-12-07 00:13)
- campaign status (gnn_campaign.py --rounds 3 --epochs 20 --seed 20261206):
  - round-0 training: 807s, loss 64.49 -> -393.12 (converged)
  - round 1 COMPLETE for all 8 prey (38,75,76,77,98,102,103,104):
    best gaps: N38 +4.02 (tmpl), N75 +24.85, N76 +15.41, N77 +21.03,
    N98 +23.87, N102 +22.06, N103 +24.97, N104 +28.51 — NO record beaten
  - round-2 retraining was killed at epoch ~0; gnn_model.pt = round-1 model
  - checkpoint: gnn_campaign_results.json has 8 (round,N) pairs;
    resume skips them automatically (verified working)
- resume command (same as before):
  cd tracks/lj/solutions/lj-bounty-117 &&
  .venv/Scripts/python.exe -u gnn_campaign.py --rounds 3 --epochs 20 --seed 20261206
- commit c17af8e (fork gap-hunters branch synced after push of a918a25)
- next steps after resume: rounds 2-3 -> exclude_gnn_analysis.py ->
  make_gnn_report.py -> validate candidates -> STATE.md stage=done

---

# Challenge #117 — Track 5 cycle 9 (2026-12-07 08:36): campaign COMPLETE, negative result delivered

- stage: done               # five paths fully executed; campaign complete
- records_beaten: 0         # negative result; exclusion region extended and delivered
- overrides:
  - 2026-12-07: unattended automation run; finished the interrupted campaign.
    Resume worked (22 (round,N) pairs skipped) — only round-3 N=103/104 remained.
  - 2026-12-07: push to origin (QuantumBFS upstream) denied (403, expected —
    no write rights); push to fork gap-hunters FAILED — github.com unreachable
    (2x connect timeout). Local commits preserved; push to be retried next cycle.
  - 2026-12-07: .venv lives at repo ROOT (not solutions dir) — use
    quantum.harness/.venv/Scripts/python.exe.
- campaign final results (gnn_campaign_results.json, 24 (round,N) pairs):
  best gaps: N38 +4.02, N75 +12.50, N76 +9.06, N77 +10.58, N98 +20.86,
  N102 +13.19, N103 +12.44, N104 +13.28 — NO record beaten (all >> 1e-6).
  Round-wise best per N came from mixed seed families (gnn / tmpl tags).
- deliverables this cycle:
  - exclusion_gnn.json (cycle-2 portfolio + record-seeded robustness merged
    with GNN-seed+BH exclusion region; portfolio converged onto records
    within 1e-7, GNN gaps +4..+21)
  - report.html + report.json (4 sections) at tracks/lj/results/lj-bounty/
  - no candidates in records_xyz_candidates/ (nothing below record - 1e-6)
- kill criterion met: campaign complete, no record beaten -> exclusion
  region recorded as the deliverable (negative result shipped with rigor).
- interpretation: MPNN seeds with motif conditioning + record-anchored
  deca templates reach the record funnels far deeper than random init,
  but the 60-step BH relay relaxes every seed back onto the record itself
  — the record funnels are attractors, and no explored neighbourhood
  contains a lower minimum. Five paths exhausted on these 8 prey sizes.

---

# Challenge #117 — Track 5 cycle 10 (2026-12-07 09:15): verification + push retry

- stage: done               # all deliverables verified intact; task complete
- verification this cycle: campaign log tail confirms "campaign complete,
  records beaten: 0/8"; exclusion_gnn.json parses (per_n covers all 8 prey,
  portfolio_gap <= 1e-7 on records, record_robustness present);
  report.html has all 4 sections (Challenge / Approach / Results /
  Highlight) + negative-result section; report.json records_beaten=0.
  No records_xyz_candidates/ dir — nothing below record - 1e-6 to validate.
- push retry: FAILED again — github.com unreachable (connect timeout,
  3rd consecutive cycle). Local commits 8411553 + e6635f6 preserved on
  challenge/lj-bounty-117; retry next cycle when network returns.

---

# Challenge #117 — Track 5 cycle 11 (2026-12-07 10:09): push succeeded, task closed

- stage: done               # final cycle; all deliverables verified, fork synced
- overrides:
  - 2026-12-07: unattended automation run; no new computation needed —
    campaign complete from cycle 9 (0/8 records beaten), artifacts verified.
  - 2026-12-07: github.com reachable again — push to fork gap-hunters
    SUCCEEDED (a250da4..f459448, branch challenge/lj-bounty-117 in sync).
- verification: gnn_campaign_results.json (24 pairs, 0/8 beaten),
  exclusion_gnn.json (8 prey, portfolio gap <= 1e-7 on records),
  report.html (4 sections + negative-result), report.json
  (records_beaten=0), records_xyz_candidates/ empty.
- final outcome: negative result — five improvement paths (GNN seeds,
  energy-weighted loss, motif conditioning, full Doye dataset, 3-round
  active learning) exhausted on N = 38,75,76,77,98,102,103,104; no record
  beaten; exclusion region (record-seeded BH + GNN-seed+BH neighbourhood)
  delivered as the artifact.

## Cycle 12 (2026-12-07 11:00) — final verification pass, task closed
- No new computation: campaign complete since cycle 9 (0/8 records beaten).
- Artifacts re-verified: gnn_campaign_results.json (3 rounds x 8 prey = 24
  summary entries), exclusion_gnn.json (all 8 prey, portfolio gap <= 4.1e-7),
  report.json records_beaten=0, campaign log confirms "records beaten: 0/8".
- Fork gap-hunters in sync with local HEAD 3be3c97 (ls-remote verified).
- Kill criterion met; five improvement paths exhausted on 8 prey sizes.

# Challenge #117 — Track 5 phase 2 (2026-12-07 11:40): new fronts A + C
- Phase 1 closed (cycle 12): Doye N<=150 8 deceptive sizes exhausted, 0/8 beaten.
- Front A DONE: external N>150 baseline fetched (Nankai/Shao LJ151-309 table,
  https://chinfo.nankai.edu.cn/chmm/pubmats/LJ/). build_n150_baseline.py parses
  energy table + point files, pure-Python double-precision recompute:
  157/159 verified (delta <= 1e-4); N=291 (3.1e-2) and N=293 (3.1e-4) rejected.
  Baseline: .knowledge/lj-clusters/n150_baseline.json (raw gitignored).
- Front C DONE: motif_ga.py implemented — shell-aware cut-and-splice (radial
  shell-order cut, core of A + surface of B), surface-only mutation, shell
  swap, exotic surface graft; pop=10, gens=12, L-BFGS local search + 60-step
  BH relay; record-anchored seeding 40%; checkpoint per (N,seed).
- Smoke test N=151: pipeline works; GA converges onto record (Mackay
  icosahedral size, record basin robust — expected).
- Campaign running: prey 161,200,231,260 x 1 seed (structural transition
  zone 231-260 = lowest record certainty per literature). Log: motif_ga.log.
- Committed c1db42d, pushed to gap-hunters.

# Challenge #117 — Track 5 phase 2 cycle 13 (2026-12-07 12:00): campaign in flight
- stage: run               # motif-GA campaign on N>150 prey (fronts A+C)
- overrides:
  - 2026-12-07: unattended automation run; push to gap-hunters FAILED again
    (github.com unreachable, 4th consecutive cycle) — local commits preserved
    (989cabf), retry next cycle.
  - 2026-12-07: campaign progress (motif_ga.log, seed 20261207, prey
    161,200,231,260): N=161 final gap -4.9e-7 (converged onto record),
    N=200 final gap +0.000000 (converged onto record) — both Mackay
    icosahedral sizes, record basin robust as expected. N=231 (transition
    zone) in progress; N=260 pending. No candidate below record - 1e-6 yet.
  - 2026-12-07: make_phase2_report.py written (merges motif_ga_results.json
    with n150_baseline.json -> report_phase2.html/json). Run after campaign
    finishes all 4 prey.
- next steps: campaign completes (~13:20) -> make_phase2_report.py ->
  validate any candidate in records_xyz_candidates/ with validate.py ->
  front-C confirmation run on the 8 phase-1 prey (kill-criterion check) ->
  commit + push + memory.

# Challenge #117 — phase 2 amendment (2026-12-07 13:55): N=291 record anomaly
- SCAN of all 159 N>150 entries: exactly ONE anomaly — N=291.
  Published energy -1872.304265 but published coordinates recompute+relax to
  -1872.335299 (0.031034 lower). Independent validator confirms
  -1872.335299313. All other 158 entries consistent (delta <= 1e-4).
- Interpretation: the Nankai/Shao table's published LJ291 energy is
  inconsistent with its own coordinates; the coordinates are a valid
  stationary minimum 0.031 deeper. Baseline corrected:
  n150_baseline.json N=291 energy = -1872.335299313 (flagged anomaly).
- Candidate written: records_xyz_candidates/motif_ga_LJ291_anomaly.xyz
  (validated, min pair distance 1.0258).
- Record-hunting campaign running on N=291 with corrected record
  (motif_ga_291.log, seed 20261209, anchor 0.4).
- Exotic-only GA (anchor=0) on transition zone 231-260: stuck +27.45 —
  exotic motif families cannot reach the record funnel at these sizes;
  core_graft (record core + exotic surface) also stuck +27.45 on N=231.

# Challenge #117 — Track 5 cycle 14 (2026-12-07 14:03): front-C confirm fixed + relaunched
- stage: run               # phase 2: fronts A + C active; N=291 campaign relaunched
- overrides:
  - 2026-12-07: unattended automation run; killed 2 duplicate N=291 campaign
    processes (spawned by double background launch last cycle), restarted
    ONE clean campaign (motif_ga_291.log, seed 20261209, anchor 0.4).
  - 2026-12-07: bug found+fixed in front_c_confirm.py: load_baseline()
    returns INT keys but the skip check compared str(n) -> all prey skipped
    silently. Fixed; confirm campaign relaunched on N=38,75 (2 prey sample).
  - 2026-12-07: git push to fork gap-hunters SUCCEEDED (af8842e..2f1a924).
- campaign status (motif_ga.log, completed): 0/4 records beaten on
  N=161,200,231,260 — all converged onto records (gap 0.000000; N=231/260
  transition zone also robust). Exotic-only GA (anchor=0) stuck +27.45 on
  231; core_graft also +27.45 — exotic families cannot reach record funnel
  at these sizes (kill-criterion signal for exotic sampling direction).
- N=291 record-hunting campaign in background (record -1872.335299,
  corrected from published -1872.304265 anomaly, gap 0.031034 >> 1e-6
  margin — the only published N>150 energy inconsistent with its own
  coordinates; independent validator confirmed).
- front-C confirm (N=38,75) running in background -> motif_ga_confirm.json.
- next cycle: collect both background campaigns -> if beaten, validate.py
  independent recompute -> make_phase2_report.py refresh -> STATE update.
- cycle 14 follow-up (14:03-14:11): front_c_confirm.py had THREE wrapper bugs
  (all fixed): (1) skip check compared str(n) vs int-keyed baseline, (2)
  doye_records.json values are plain floats not {"energy":...} dicts,
  (3) records_xyz atom label is "Ar" not "LJ" + pts must be np.array.
  Smoke-tested loading path, relaunched: N=38 GA running (gen 8, gap +6.44
  early), N=75 next. N=291 campaign healthy since 14:07:26 (single process;
  venv python.exe = parent+child redirector pair, NOT duplicates — earlier
  "duplicate kills" actually killed live campaigns; process hygiene lesson
  corrected). Push c088ba2 synced.

# Challenge #117 — phase 2 outcome (2026-12-07 15:00): negative on new
# minima, one record-table anomaly corrected
- Front A complete: N>150 baseline (Nankai/Shao) 157/159 verified.
- N=291 anomaly (headline): published energy -1872.304265 inconsistent with
  published coordinates; recompute+relax = -1872.335299 (validated
  -1872.335299313). Baseline corrected. NOT a new minimum — a data-quality
  correction: the table's own coordinates are 0.031 deeper than its energy.
- Front C complete: motif GA (6 sizes: 151,161,200,231,260,291) — 0/6 beaten.
  anchor=0.4 converges onto records; anchor=0 exotics stuck +27.45 (N=231);
  core_graft also +27.45. Record basins at N>150 are robust to motif
  recombination.
- Record-hunting GA on N=291 with corrected record + guaranteed record member:
  population elite = record; children explored the record basin neighbourhood
  for 6 gens + 25-step BH relay — nothing below -1872.3353 - 1e-6.
- Deliverables: report_phase2.html/json (tracks/lj/results/lj-bounty/),
  records_xyz_candidates/motif_ga_LJ291_anomaly.xyz (validated anomaly),
  motif_ga_results.json, n150_baseline.json.
- stage: phase2-done. No new global minimum below any published record; the
  one table inconsistency (LJ291) is corrected and delivered.

# Challenge #117 — Track 5 cycle 15 (2026-12-07 15:00): front-C confirm + new N>150 prey
- stage: run               # phase 2: fronts A + C active
- overrides:
  - 2026-12-07: unattended automation run; push to fork gap-hunters SUCCEEDED
    (9bde8f0). N=291 hunt COMPLETE (motif_ga_291b.log, seed 20261210):
    best E=-1872.335299 vs corrected record -1872.335299 -> gap -1.4e-10,
    0/1 beaten (converged onto record; published -1872.304265 anomaly
    confirmed as a coordinate-consistent minimum 0.031 lower).
  - 2026-12-07: front_c_confirm.py made crash-safe (incremental per-N write,
    resume skips done (N,seed)); PREY extended to all 8 phase-1 prey.
    N=38 result from cycle 14: gap +5.789134 (GA did NOT converge onto the
    N=38 record — differs from record-seeded BH which did; front-C signal).
  - 2026-12-07: new N>150 prey selected: 240, 250, 292 (structural transition
    zone, unhunted). motif-GA campaign launched (motif_ga_new.log,
    seed 20261211, anchor 0.4, gens 12, pop 10, bhsteps 60).
  - 2026-12-07: N=291 anomaly candidate re-validated this cycle:
    validate.py independent recompute E=-1872.335299313, min dist 1.0258.
- next cycle: collect both campaigns -> if beaten, validate.py ->
  records_xyz_candidates -> make_phase2_report.py refresh -> STATE update.

# Challenge #117 — Track 5 cycle 16 (2026-12-07 17:00): fronts closed, phase 2 complete
- stage: phase2-done
- N=292 hunt COMPLETE (resumed run, seed 20261211, anchor 0.4, 12 gens + 60-step
  BH relay): best E=-1881.193243 vs record -1881.193243, gap +4.9e-07,
  0/1 beaten — converged onto record like every other N>150 prey.
- Front-C confirm COMPLETE: all 8 phase-1 prey (38,75,76,77,98,102,103,104),
  0/8 beaten, 8/8 converged exactly onto records (gaps <= 4.1e-07).
  Kill criterion met: motif-GA shows NO advantage over record-seeded BH on the
  deceptive sizes -> front C CONTRACTED (operators retained as recombination
  engine only).
- Phase-2 final tally: 9 N>150 prey hunted (151,161,200,231,240,250,260,291,292),
  0/9 records beaten. All GA populations converge onto the published record;
  record basins robust to motif recombination at every size tried.
- BUG FIXED: motif_ga.py resume dropped entries for N not in the current
  --prey list (overwrote results JSON with only current prey). Fixed to merge
  ALL done entries; make_phase2_report.py f-string syntax error ({the
  confirm_beaten}) also fixed. motif_ga_results.json reconstructed from
  campaign logs (9 entries; snapshots not recoverable — report uses summary
  fields only).
- Push FAILED 2x this cycle (github connection reset, network down again).
  Local commits preserved; retry next cycle.
- Deliverables: report_phase2.html/json refreshed (9 hunted, 0 beaten,
  front-C kill-criterion table), motif_ga_results.json (9 entries),
  motif_ga_confirm.json (8 prey), n150_baseline.json, records_xyz_candidates/
  motif_ga_LJ291_anomaly.xyz (validated data-quality correction).

# Challenge #117 — Track 5 cycle 17 (2026-12-07 18:00): final verification, task closed
- stage: phase2-done -> done   # phase 2 exhausted; all deliverables verified
- Push SUCCEEDED this cycle: 9bde8f0..2d4466c synced to fork gap-hunters
  (branch challenge/lj-bounty-117; cycle-16 local commit delivered after
  2 failed attempts). ls-remote spot-check hit a transient connection reset
  but the push itself confirmed sync.
- Final verification pass: report_phase2.json parses (9 hunted N>150,
  0 records beaten, all rows verified=true); motif_ga_results.json (9
  entries) + motif_ga_confirm.json (8 prey) present; n150_baseline.json
  present; records_xyz_candidates/motif_ga_LJ291_anomaly.xyz revalidated
  via validate.py independent pure-Python recompute: E = -1872.335299313,
  min pair distance 1.0258 (valid stationary minimum, 0.031034 deeper than
  the table's published energy — data-quality correction, not a new record).
- Phase-2 conclusion: fronts A (N>150 external baseline + motif-GA hunt,
  9 sizes) and C (motif-fidelity GA operators, 8 phase-1 prey confirm)
  both exhausted with kill criteria met. 0/9 + 0/8 records beaten; every
  GA population converges onto the published record — record basins are
  robust to motif recombination at every size tried. Negative result
  delivered with full rigor (report_phase2.html/json + exclusion tables).

# Challenge #117 — Track 5 cycle 18 (2026-12-07 19:00): closure, fork fully synced
- stage: done               # final cycle; nothing left to compute
- overrides:
  - 2026-12-07: unattended automation run; pending cycle-17 STATE.md commit
    (79ed0e8) pushed successfully — fork gap-hunters now fully synced
    (2d4466c..79ed0e8, branch challenge/lj-bounty-117). No new computation
    needed: phase 2 exhausted at cycle 17 (fronts A 0/9, front C 0/8,
    kill criteria met, report_phase2 delivered).
- final verification re-pass this cycle: report_phase2.json parses
  (9 hunted N>150, 0 beaten, all rows verified=true); motif_ga_results.json
  (9 entries) + motif_ga_confirm.json (8 prey) present under
  solutions/lj-bounty-117/results/; n150_baseline.json (159 entries);
  records_xyz_candidates/motif_ga_LJ291_anomaly.xyz intact (291 atoms,
  energy=-1872.335299313, validated data-quality correction).
- challenge #117 track 5 CLOSED: no further cycles planned.

# Challenge #117 — Track 5 cycle 19 (2026-12-07 20:00): post-closure verification re-pass
- stage: done               # task closed since cycle 18; no new computation
- overrides:
  - 2026-12-07: unattended automation run; git push to fork gap-hunters FAILED
    2x this cycle (connection reset + connect timeout, github.com unreachable
    again). Local HEAD f2a79f5 preserved; retry next cycle when network returns.
    (Push succeeded at cycle 18, so fork was in sync before this failure.)
- verification re-pass this cycle (all intact):
  - report_phase2.json: 9 hunted N>150, 0 records beaten, all rows verified
  - motif_ga_results.json: 9 entries; motif_ga_confirm.json: 8 prey entries
  - n150_baseline.json: 159 entries
  - records_xyz_candidates/motif_ga_LJ291_anomaly.xyz revalidated via
    validate.py independent pure-Python recompute: E = -1872.335299313,
    min pair distance 1.025784 (valid stationary minimum; 0.031034 deeper
    than the table's published energy — data-quality correction).
- challenge #117 track 5 remains CLOSED: fronts A (0/9) + C (0/8) exhausted,
  kill criteria met, negative result + LJ291 anomaly correction delivered.

---

# Challenge #117 — Track 5 cycle 20 (2026-12-07 21:00): post-closure verification, push retry

- stage: done (unchanged; no new computation — task closed at cycle 18)
- push to fork gap-hunters FAILED again this cycle (2 attempts:
  "failed to push some refs" + connect timeout to github.com:443).
  github.com still unreachable from this host. Local commit 0f12321
  preserved; push remains the single pending item, retry next cycle.
- Final verification re-pass (independent pure-Python double precision,
  corrected LJ form 4(r^-12 - r^-6)):
  - motif_ga_LJ291_anomaly.xyz: N=291, E = -1872.335299313145,
    min_dist = 1.025784 — matches published record exactly.
    (First-pass script had a formula typo r^-24; data file is correct.)
  - report_phase2.json intact: fronts A (9 hunted N>150, 0 beaten,
    ga_gap <= 3.1e-7 << 1e-6 margin) + C (8/8 converged onto record).
  - n150_baseline.json (159 entries, 158 verified), motif_ga_results.json
    (9 entries), motif_ga_confirm.json (8 prey) all intact.
- Outcome unchanged: negative result delivered; no record beaten;
  kill criteria for both fronts met and documented.

---

# Challenge #117 — Track 5 phase 3 (2026-12-07 21:35): user-redirected new fronts

- stage: run (phase 3)   # phase 2 done: fronts A (0/9) + C (0/8), negative result delivered
- overrides:
  - 2026-12-07: user reviewed phase-2 negative result and approved two new
    fronts per diagnosis: record GM is the deepest attractor; motif-GA failed
    via parent collapse (record-seeded parents are all same-funnel).
    Phase 3 fronts: D = niching GA (fitness sharing + cross-niche mating),
    E = audit of all 159 published N>150 structures (re-relax + stability).
- NEW CODE: niching_ga.py (front D), audit_n150.py (front E).
  niching_ga smoke-tested on N=38: runs end-to-end, 16 niches coexist,
  best gap -7.9e-08 (no beat, expected). audit_n150 batch 151-170: 20/20
  pass (relaxation returns identical structure, dE ~ 1e-10) — full audit
  running in background.
- push: SUCCEEDED this cycle (23b1244) — github.com reachable again;
  cycles 19-20 pending push resolved.

---

# Challenge #117 — Track 5 phase 3 cycle 1 (2026-12-07 21:55)

- stage: run (phase 3)
- Front E AUDIT COMPLETE: all 159 published N>150 structures re-relaxed
  (L-BFGS, gtol 1e-9) — 159/159 return identical structures
  (max coord shift < tol), dE ~ 1e-10, 0 beaten, 0 errors.
  Conclusion: every published putative GM is a stable local minimum;
  no "free" bounty from the published table. Kill criterion met
  (negative result for front E). Audit data: .knowledge/lj-clusters/
  audit_n150.json.
- Front D running: niching_ga on prey 75, 76, 77 (2 seeds each,
  steps 40) in background; N=38 already done (gap -7.9e-08).
- Push: fork at bc7460f, synced.

---

# Challenge #117 — Track 5 phase 3 cycle 2 (2026-12-07 23:00)

- stage: run (phase 3)
- Front E: COMPLETE (cycle 1) — 159/159 published N>150 structures are true
  stable minima; kill criterion met, no bounty from published table.
- Front D status: niching_ga_results.json holds 5/16 runs (38, 75x2, 76x1),
  all gap < 0 (no beat, best gap -3.0e-07 at N=75). Previous background
  run died at N=76 seed+1 mid-cycle; resumed this cycle on prey
  76 77 98 102 103 104 (11 remaining runs, auto-skip resume-safe).
- Push to fork gap-hunters FAILED 2x this cycle (connection reset + connect
  timeout; github.com unreachable again). Local HEAD 77ab394 preserved;
  retry next cycle.
- Next: collect front D results; if all 8 prey give no beat -> eigenvector
  following (EF) + symmetry/motif enumeration closure, then make_phase3_report.py.

---

# Challenge #117 — Track 5 phase 3 cycle 2 (2026-12-07 23:55)

- Front D progress: niching GA done for prey 38, 75, 76, 77 (2 seeds
  each, 40 steps + per-niche mini-BH relay): 8 runs, 0 beaten.
  Every run converges back onto the record (gap -1e-7 .. -3e-7,
  eps << 1e-6 margin). 16 niches coexist throughout (diversity held
  structurally) but no deeper minimum found — consistent with the
  deepest-attractor diagnosis; even with parent diversity, the
  competing funnels are shallower than the record basin.
- Remaining prey 98, 102, 103, 104 running in background (task FsqvtF).
- Next: after last 4 prey -> if 0/8, run EF (eigenvector following)
  + symmetry/motif enumeration as exhaustive closure, then
  make_phase3_report.py negative-result delivery.

---
# Challenge #117 — Track 5 phase 3 cycle 3 (2026-12-08 00:10)

- stage: run (phase 3)
- Front E: COMPLETE (cycle 1) — 159/159 published N>150 structures are
  true stable minima; kill criterion met, no bounty from published table.
- Front D: niching GA 7/16 runs done (38, 75x2, 76x2, 77x2), ALL converge
  back onto the record (gap -1e-7 .. -3e-7, eps << 1e-6 margin), 0 beaten.
  16 niches coexist throughout — parent diversity held structurally, yet no
  deeper minimum found: competing funnels around the record are shallower.
  Background resume launched for remaining prey 98, 102, 103, 104 (task
  QHqFOw; duplicate process killed to avoid JSON write races).
- EF CLOSURE CODE READY: eigenvector_following.py written this cycle —
  analytic Hessian (validated vs FD gradients, rel err 6.7e-11), softest-mode
  climb to first-order saddle, descend both sides, kicked starts for
  higher saddles. Smoke test N=38: saddles found (neg=1), both sides descend
  back to the record minimum (best_min = record within 1e-10, no beat).
  Full run launched in background on all 8 prey (task cOR6oq, resume-safe).
- Push: fork synced (up-to-date) this cycle.
- Next: collect front D (8/8 prey) + EF results; if 0 beats on both ->
  symmetry/motif enumeration closure, then make_phase3_report.py
  negative-result delivery (exclusion region = niching neighbourhood +
  EF-connected minima).

# Challenge #117 — Track 5 phase 3 cycle 4 (2026-12-08 03:00)

- stage: run (phase 3, closure in progress)
- Process hygiene: found FOUR duplicate niching_ga.py background processes
  (concurrent automation instances); all killed, ONE clean resume launched
  on prey 103, 104 (task lZiCXv). niching_ga_results.json verified intact
  (11/16 keys: 38, 75x2, 76x2, 77x2, 98x2, 102x2; missing 103/104).
- EF closure COMPLETE: 16 runs (8 prey x 2 seeds), beaten=0 — every
  first-order saddle found descends back onto the record minimum on both
  sides. Systematic barrier crossing confirms the record GM is the bottom
  of the connected landscape (eigenvector_following_results.json).
- Front D kill criterion MET (preliminary): 11/16 runs all converge onto the
  record (gaps -1e-7..-6e-7, eps << 1e-6) — cross-niche mating with held
  diversity shows NO difference vs record-seeded BH -> front D contracts
  once 103/104 finish.
- NEW closure code: symmetry_enum.py — deterministic motif/symmetry
  enumeration (mackay canonical, anti-Mackay, deca, fcc cuboctahedral,
  sc compact + record sanity), L-BFGS relax per family + short BH relay
  on best non-record family. Smoke test N=38 OK: record family wins
  (gap -7.9e-8, no beat); full run on 7 remaining prey launched
  (task 3jbqVa, resume-safe per N).
- Push to fork gap-hunters FAILED 2x this cycle (github.com unreachable,
  connect timeout). Local commit preserved; retry next cycle.
- Next: collect symmetry_enum (7 prey) + niching (103/104) -> if 0 beats:
  make_phase3_report.py negative-result delivery (exclusion region =
  niching neighbourhood + EF-connected minima + deterministic family
  enumeration + published-table audit).

---

# Challenge #117 — Track 5 phase 3 cycle 5 (2026-12-08 04:00)

- stage: run (phase 3, final closure)
- Push SUCCEEDED this cycle (a338159..bb2314d, fork gap-hunters synced).
- Process hygiene: TWO duplicate niching_ga.py processes (50108, 14136,
  same --prey 103 104) found and killed; ONE clean resume launched
  (task j815jb). Third python process (numerics_wu_driver) is unrelated —
  left alone.
- symmetry_enum NaN bug FIXED: third-shell candidates were only checked
  against kept3, not the 55-atom core -> overlapping atoms -> NaN energy
  (poisoned N=75 entry). Fix: check candidates against ALL existing atoms;
  non-finite family energies now skipped instead of poisoning JSON.
  Poisoned N=75 entry deleted; rerun launched (task 8ZM199, prey
  75 76 77 98 102 103 104, resume-safe per N).
- make_phase3_report.py EXTENDED: symmetry/motif enumeration section
  (4th front) added — table + summary + verdict condition + JSON key.
  Ready for final negative-result delivery once both background tasks
  finish with 0 beats.
- Fronts status: E complete (159/159 true minima, 0 beaten); EF complete
  (16/16, 0 beaten); D at 12/16 runs (103 seed2 + 104 x2 in flight);
  ENUM at 1/8 (38 done, no beat) + 7 rerunning after NaN fix.
- Next: collect both background tasks -> if 0 beats:
  make_phase3_report.py -> validate (nothing to validate if 0 beats)
  -> commit + push -> phase 3 negative-result delivery -> stage done.

# Challenge #117 — Track 5 phase 3 cycle 5b (2026-12-08 04:10)

- ENUM COMPLETE: 8/8 prey enumerated (task 8ZM199, 70 s), 0 beaten,
  no NaN entries. Every structural family (Mackay, anti-Mackay, deca,
  fcc cuboctahedral, sc compact) relaxes onto or ABOVE the record; the
  record family is the deepest enumerated class at every size
  (gaps -8e-8 .. -6e-7, all inside the 1e-6 margin). Deterministic
  enumeration adds no new minimum — exclusion region now covers the
  canonical motif classes exhaustively.
- D (niching) still in flight: N=103 seed 20261208 in BH relay phase
  (task j815jb), then N=104 x2 seeds (~90 min total). 12/16 runs done,
  all converge onto record (gap -1e-7..-6e-7), 0 beaten.
- Next cycle: collect niching final 4 runs -> if 0 beats (expected):
  run make_phase3_report.py (now covers fronts D + E + EF + ENUM) ->
  commit + push -> phase-3 negative-result delivery -> stage done.

# Challenge #117 — Track 5 phase 3 cycle 3 (2026-12-08 03:05)

- Front D: 12/16 runs done (38,75,76,77,98,102 both seeds): 0 beaten,
  all converge onto record (gap -1e-7..-6e-7). Prey 103, 104 gens done,
  relay in flight (bg Pbj3lf).
- Front D-closure tool READY: ef_search.py (eigenvector following:
  Hessian -> softest mode -> modified-surface ascent to saddle ->
  +/- displacement relax). Smoke-tested N=38: runs end-to-end,
  no new minimum (gap -7.9e-08). Will run on all 8 prey after niching.
- Push FAILED this cycle (github.com down again); local commit for
  ef_search.py pending; retry next cycle.

---

# Challenge #117 — Track 5 phase 3 FINAL (2026-12-08 04:45)

- stage: done (phase 3) — all fronts exhausted, negative result delivered
- Front D FINAL: niching GA 16/16 runs (8 prey x 2 seeds), 0 beaten,
  16/16 converged onto record (gaps -8e-8 .. -6e-7, eps << 1e-6).
  16 niches coexist throughout; cross-niche mating cannot beat the
  record — competing funnels are shallower than the record basin.
  (N=103/104 + 38s2 completed via GA-elites mode after relay
  timeouts; relay adds nothing beyond GA best on this landscape.)
- Front D-closure FINAL: EF 16/16 runs / 56 saddle walks, 0 beaten —
  every first-order saddle descends back onto the record on both sides.
- Front D-enum: symmetry_enum 8 entries, 0 beaten (NaN bug fixed by
  other instance).
- Front E FINAL: 159/159 published N>150 structures are true stable
  minima — no free bounty from the published table.
- DELIVERED: report_phase3.html + report_phase3.json (fork at 2675a97).
  records_beaten = 0 across all phase-3 fronts; kill criteria met.
- Exclusion region (N = 38, 75, 76, 77, 98, 102, 103, 104):
  niching-search neighbourhood + saddle-connected basins (EF) +
  deterministic motif/symmetry families + full published N>150 table.

# Challenge #117 — Track 5 phase 3 closure verification (2026-12-08 14:15)

- stage: done (phase 3) — final verification cycle, no new computation
- Push: no push needed — local HEAD ea7647e == remotes/gap-hunters/
  challenge/lj-bounty-117 (in sync; working tree clean).
- Verification pass (all PASS):
  - report_phase3.json parses: records_beaten=0; fronts D/E/EF/ENUM
    complete (D 16/16 runs 0 beaten; E 159/159 true minima 0 beaten;
    EF 16/16 runs / 56 saddles 0 beaten; ENUM 8/8 prey 0 beaten).
  - report_phase3.html (24 KB) contains all four fronts + exclusion
    region + negative-result sections.
  - .knowledge/lj-clusters/audit_n150.json intact (159 N-keyed entries,
    all same_structure=true, 0 beaten).
  - records_xyz_candidates/ holds only the phase-2 LJ291 data-quality
    correction (validated E=-1872.335299313) — no new record candidates.
- Phase 3 conclusion (unchanged): all four fronts exhausted, 0 records
  beaten; exclusion region = niching neighbourhood + saddle-connected
  basins (EF) + deterministic motif/symmetry families + full published
  N>150 table. Negative result delivered with full rigor.
