"""Motif-preserving genetic algorithm for LJ cluster record hunting (Plan C).

Why: record-seeded BH only explores the record basin's immediate neighbourhood
(Cartesian kicks). The exclusion analysis says the only viable gap is
large-scale motif recombination — cut-and-splice that keeps structural cores
(Mackay icosahedron shells / Marks deca layers / fcc fragments) intact while
recombining surface atoms.

Operators (all motif-preserving):
  1. shell-aware cut-and-splice: child = inner shells (core) of parent A +
     outer shells of parent B, cut along radial shell order (not a random
     Cartesian plane), then L-BFGS relax.
  2. surface-only mutation: Gaussian kicks applied to outer-shell atoms only;
     core coordinates untouched.
  3. shell swap: exchange complete outer shells between two parents.
  4. exotic surface graft: replace outer atoms with surface sites from a
     different motif family builder (Mackay caps / fcc lattice sites).

Population seeding: 40% record-anchored (published putative GM coordinates from
the external N>150 baseline), 30% Mackay fragments, 20% fcc lattice seeds,
10% random soft spheres. Local search = L-BFGS; final relay = basin-hopping.

Checkpointing: per-N results written to results/motif_ga_results.json;
resume skips N already present.
"""
import argparse
import datetime as _dt
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)

from ljcore import lj_energy_grad, lbfgs_relax  # noqa: E402
from optimizers import basin_hopping  # noqa: E402
from structures import (  # noqa: E402
    deca_fragment, lattice_seed, mackay_fragment, random_soft_sphere)

BASELINE = os.path.join(REPO, ".knowledge", "lj-clusters", "n150_baseline.json")
RAW = os.path.join(REPO, ".knowledge", "lj-clusters", "n150_raw",
                   "LJ151-309")
OUTDIR = os.path.join(HERE, "results")
RESULTS = os.path.join(OUTDIR, "motif_ga_results.json")
CAND = os.path.join(REPO, "tracks", "lj", "results", "lj-bounty",
                    "records_xyz_candidates")

POP = 10
GENS = 12
MARGIN = 1e-6


def log(msg):
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def load_baseline():
    with open(BASELINE, "r", encoding="utf-8") as fh:
        return {int(k): v for k, v in json.load(fh).items()}


def load_record_points(n):
    path = os.path.join(RAW, f"{n}.TXT")
    if not os.path.exists(path):
        return None
    pts = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 3:
                try:
                    pts.append((float(parts[0]), float(parts[1]),
                                float(parts[2])))
                except ValueError:
                    continue
    return np.array(pts) if len(pts) == n else None


def relax(x, gtol=1e-8, maxiter=300):
    x, E = lbfgs_relax(x, lambda q: lj_energy_grad(q)[0],
                       lambda q: lj_energy_grad(q)[1],
                       maxiter=maxiter, gtol=gtol)
    return x, E


def shells(x):
    """Atom radii from COM, sorted -> (order, radii)."""
    com = x.mean(axis=0)
    r = np.linalg.norm(x - com, axis=1)
    order = np.argsort(r)
    return order, r[order]


def shell_cut_splice(a, b, rng, n):
    """Core of A + surface of B, cut along radial shell order."""
    oa, ra = shells(a)
    _, rb = shells(b)
    k = int(rng.integers(max(5, n // 4), max(6, n - 5)))
    child = np.vstack([a[oa[:k]], b[oa[k:]]])
    return child


def surface_mutate(x, rng, frac=0.3, sigma=0.15):
    """Kick only outer-shell atoms."""
    order, _ = shells(x)
    n_surf = max(3, int(n_ := len(x) * frac))
    idx = order[-n_surf:]
    child = x.copy()
    child[idx] += rng.normal(0, sigma, size=(len(idx), 3))
    return child


def shell_swap(a, b, rng):
    """Exchange complete outer shells between parents."""
    n = len(a)
    k = int(rng.integers(max(5, n // 4), max(6, n - 5)))
    oa, _ = shells(a)
    ob, _ = shells(b)
    return np.vstack([a[oa[:k]], b[ob[k:]]])


def exotic_graft(x, rng, family):
    """Replace outer atoms with surface atoms from another motif family."""
    n = len(x)
    order, _ = shells(x)
    k = int(n * 0.7)
    core = x[order[:k]]
    fam = {"mackay": mackay_fragment, "fcc": lattice_seed,
           "deca": deca_fragment}
    surf = fam[["mackay", "fcc", "deca"][family % 3]](n, rng)
    o, _ = shells(surf)
    child = np.vstack([core, surf[o[k:]]])
    return child


def core_graft(record_x, rng, family, core_frac=0.7):
    """Record's deep shells as immutable core + exotic surface atoms.

    The middle path between anchor=0 (exotics can't reach the record funnel)
    and anchor=0.4 (population collapses onto the record): keep the record's
    structural core, explore surface motif space from other families.
    """
    n = len(record_x)
    order, _ = shells(record_x)
    k = int(n * core_frac)
    core = record_x[order[:k]]
    fam = {"mackay": mackay_fragment, "fcc": lattice_seed,
           "deca": deca_fragment}
    surf = fam[["mackay", "fcc", "deca"][family % 3]](n, rng)
    o, _ = shells(surf)
    child = np.vstack([core, surf[o[k:]]])
    return child


def init_population(n, rng, record_x, anchor=0.4, pop=POP):
    """anchor=0 -> pure motif-family population (no record coordinates)."""
    members = []
    if record_x is not None and anchor > 0:
        # guaranteed record member: it anchors the elite and its children
        # (surface mutations / core grafts) explore the record basin's
        # neighbourhood, where a new lower minimum could hide
        members.append(record_x.copy())
        if rng.random() < anchor:
            members.append(record_x + rng.normal(0, 0.05, record_x.shape))
    builders = [lambda: mackay_fragment(n, rng),
                lambda: lattice_seed(n, rng),
                lambda: random_soft_sphere(n, rng),
                lambda: deca_fragment(n, rng)]
    while len(members) < pop:
        r = rng.random()
        if r < 0.3:
            x = builders[0]()          # Mackay icosahedral family
        elif r < 0.55:
            x = builders[1]()          # fcc lattice family
        elif r < 0.75:
            x = builders[2]()          # random compact
        else:
            x = builders[3]()          # Marks decahedral family (exotic)
        members.append(x)
    scored = [relax(x) for x in members]
    return scored


def ga_run(n, record_E, rng, gens=GENS, pop=POP, anchor=0.4):
    record_x = load_record_points(n)
    scored = init_population(n, rng, record_x, anchor, pop)
    scored.sort(key=lambda t: t[1])
    log(f"  N={n} init best E={scored[0][1]:.6f} (record {record_E:.6f})")
    for g in range(1, gens + 1):
        children = []
        for _ in range(pop):
            op = rng.random()
            if op < 0.40:
                i, j = rng.choice(len(scored), 2, replace=False)
                child = shell_cut_splice(scored[i][0], scored[j][0], rng, n)
            elif op < 0.65:
                i = rng.integers(0, len(scored))
                child = surface_mutate(scored[i][0], rng)
            elif op < 0.80:
                i, j = rng.choice(len(scored), 2, replace=False)
                child = shell_swap(scored[i][0], scored[j][0], rng)
            elif op < 0.92:
                i = rng.integers(0, len(scored))
                fam = rng.integers(0, 3)
                child = exotic_graft(scored[i][0], rng, fam)
            else:
                fam = rng.integers(0, 3)
                child = core_graft(record_x, rng, fam)
            children.append(relax(child))
        merged = scored + children
        merged.sort(key=lambda t: t[1])
        scored = merged[:pop]
        if scored[0][1] < record_E - MARGIN:
            log(f"  N={n} gen {g}: BEATEN E={scored[0][1]:.6f}")
            return scored[0]
        log(f"  N={n} gen {g} best={scored[0][1]:.6f} "
            f"(gap {scored[0][1] - record_E:+.4f})")
    return scored[0]


def run_n(n, baseline, seed, anchor=0.4, gens=GENS, pop=POP, bhsteps=60):
    rng = np.random.default_rng(seed)
    record_E = baseline[n]["energy"]
    t0 = time.time()
    best = ga_run(n, record_E, rng, gens=gens, pop=pop, anchor=anchor)
    # BH relay on the GA winner
    x, E, hist = basin_hopping(n, seed + 777, steps=bhsteps, T=0.15,
                                scale=0.35, seed_mode="mixed")
    if E < best[1]:
        best = (x, E)
    dt = time.time() - t0
    gap = best[1] - record_E
    log(f"  N={n} final best E={best[1]:.6f} (record {record_E:.6f}, "
        f"gap {gap:+.6f}, {dt:.0f}s)")
    return {"n": n, "record": record_E, "best": float(best[1]),
            "gap": float(gap), "beaten": bool(gap < -MARGIN),
            "seed": seed, "wall_s": dt,
            "best_snapshot": [float(v) for v in best[0].ravel()]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prey", type=str, default="151,152,155,160",
                    help="comma-separated N values")
    ap.add_argument("--seeds", type=int, default=2, help="GA runs per N")
    ap.add_argument("--seed0", type=int, default=20261207)
    ap.add_argument("--anchor", type=float, default=0.4,
                    help="fraction of record-anchored seeds (0 = exotic only)")
    ap.add_argument("--gens", type=int, default=GENS, help="GA generations")
    ap.add_argument("--pop", type=int, default=POP, help="population size")
    ap.add_argument("--bhsteps", type=int, default=60,
                    help="basin-hopping relay steps")
    args = ap.parse_args()
    prey = [int(p) for p in args.prey.split(",")]
    baseline = load_baseline()
    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(CAND, exist_ok=True)
    done = {}
    if os.path.exists(RESULTS):
        with open(RESULTS, "r", encoding="utf-8") as fh:
            for e in json.load(fh):
                done[(e["n"], e["seed"], e.get("anchor", 0.4))] = e
    # resume: keep ALL previously completed entries (not just current prey)
    results = list(done.values())
    results.sort(key=lambda e: (e["n"], e["seed"]))
    beaten = [ (e["n"], e) for e in results if e["beaten"] ]
    for n in prey:
        if n not in baseline:
            log(f"N={n} not in verified baseline, skipping")
            continue
        for s in range(args.seeds):
            key = (n, args.seed0 + s, round(args.anchor, 2))
            if key in done:
                log(f"N={n} seed {args.seed0 + s} anchor {args.anchor} "
                    f"already done, skipping")
                continue
            log(f"=== N={n} GA seed {args.seed0 + s} anchor {args.anchor} ===")
            entry = run_n(n, baseline, args.seed0 + s, anchor=args.anchor,
                         gens=args.gens, pop=args.pop,
                         bhsteps=args.bhsteps)
            entry["anchor"] = round(args.anchor, 2)
            results.append(entry)
            with open(RESULTS, "w", encoding="utf-8") as fh:
                json.dump(results, fh, indent=1)
            if entry["beaten"]:
                beaten.append((n, entry))
                # persist candidate xyz for independent validation
                snap = np.array(entry["best_snapshot"]).reshape(-1, 3)
                path = os.path.join(CAND, f"motif_ga_LJ{n}_s{args.seed0 + s}.xyz")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(f"{n} atoms\n")
                    fh.write(f"energy={entry['best']:.9f} motif_ga\n")
                    for xi in snap:
                        fh.write(f"LJ {xi[0]:.10f} {xi[1]:.10f} {xi[2]:.10f}\n")
                log(f"  N={n} CANDIDATE written: {path}")
    log(f"motif GA campaign done -> {RESULTS}, records beaten: "
        f"{len(beaten)} / {len(set(r['n'] for r in results))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
