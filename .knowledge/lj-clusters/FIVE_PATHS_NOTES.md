# Five improvement paths — implementation notes (cycle 7, 2026-12-06)

Target: beat Doye LJ cluster records on deceptive sizes
N = 38, 75, 76, 77, 98, 102, 103, 104.

## Path 4 — full Doye dataset (DONE)
- Downloaded official LJ.tar from doye.chem.ox.ac.uk (156 point files,
  N=10..155 + 8 icosahedral variants).
- Parsed into .knowledge/lj-clusters/doye_full/dataset.json via
  build_dataset.py; every structure's energy recomputed with from-scratch
  ljcore (double precision): **148/148 records match Doye table,
  0 mismatches** (published values rounded to 6 dp).
- Training set: 148 records x 20 rotations+perturbations = ~2960 samples.

## Path 2 — energy-weighted loss (DONE)
- torch_lj_energy(): differentiable LJ energy inside the autograd graph.
- Loss = E_LJ(prediction) + 0.05 * MSE(prediction, target). The energy
  term dominates by ~4 orders of magnitude, so the model learns
  "which configurations are low-energy" rather than "coordinates near
  the record". Coordinate MSE only keeps geometry physical.

## Path 3 — motif-conditioned generation (DONE)
- MPNN conditions on (N, motif): motif embedding (mix/fcc/deca/icosa)
  + N embedding fed to every node.
- fcc template seed (N=38): compact fcc lattice fragment scaled to LJ
  equilibrium NN distance + surface-atom perturbation — lands in the
  fcc truncated-octahedron funnel family.
- deca template seeds (N=75-77, 98, 102-104): record-anchored Marks
  decahedra family seeds (Doye record coords + surface perturbation).

## Path 1 — GNN seed -> LBFGS -> BH relay (RUNNING)
- 8 MPNN-denoised seeds + 4 template seeds per N per round;
  each seed: MPNN denoise (25 iters, annealed noise) -> LBFGS ->
  60-step BH relay (perturb + relax + Metropolis, adaptive scale).

## Path 5 — active learning (RUNNING)
- 3 rounds: generate -> refine -> keep best per N -> retrain MPNN on
  Doye table + pool. Logs: gnn_campaign.log (timestamps + seeds).

## Verification
- Any candidate with E < record - 1e-6 written to
  tracks/lj/results/lj-bounty/records_xyz_candidates/ for independent
  pure-Python double-precision recompute (validate.py, no optimizer path).
