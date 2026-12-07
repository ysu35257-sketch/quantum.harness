"""Front D: niching genetic algorithm — fixes the parent-collapse failure of
motif_ga (front C).

Diagnosis: record-seeded parents all encode the SAME funnel, so recombination
is self-replication of the record. Fix:
  1. fitness sharing: shared_fitness = E / niche_count(individual), where niche
     membership = structural-descriptor distance (coordination histogram +
     radial shell composition). Crowded niches get penalised -> competing
     funnel minima survive in the population.
  2. cross-niche mating: parents are drawn from DIFFERENT niches (record
     basin individual x competing-basin individual), so children inherit
     genuinely discordant structural genes.
  3. final relay: basin-hopping from the best individual of every niche.

Seeds per prey N: record xyz + Mackay/deca/fcc fragments + random spheres
(diverse by construction). Local search: L-BFGS. Checkpoint per (N, seed).

Usage:
  python niching_ga.py --prey 38 75 76 --steps 40
"""
import argparse
import datetime as _dt
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)

from ljcore import lj_energy_grad, lbfgs_relax  # noqa: E402
from structures import (  # noqa: E402
    deca_fragment, lattice_seed, mackay_fragment, random_soft_sphere)

RECORDS_XYZ = os.path.join(REPO, "tracks", "lj", "results", "lj-bounty",
                           "records_xyz")
CAND = os.path.join(REPO, "tracks", "lj", "results", "lj-bounty",
                    "records_xyz_candidates")
OUTDIR = os.path.join(HERE, "results")
RESULTS = os.path.join(OUTDIR, "niching_ga_results.json")

POP = 16
GENS = 8
MARGIN = 1e-6
DESPER = 0.30          # niche-distance threshold (descriptor L1 units)
PREY = (38, 75, 76, 77, 98, 102, 103, 104)


def log(msg):
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _E(x):
    return lj_energy_grad(x)[0]


def _g(x):
    return lj_energy_grad(x)[1]


def load_record(n):
    path = os.path.join(RECORDS_XYZ, f"{n}.xyz")
    if not os.path.exists(path):
        return None
    lines = open(path).read().splitlines()
    pts = []
    for line in lines[2:]:
        p = line.split()
        if len(p) >= 4:
            pts.append([float(p[1]), float(p[2]), float(p[3])])
    return np.array(pts, dtype=np.float64)


def descriptor(x):
    """Cheap structural fingerprint: coordination histogram + radial shells."""
    n = len(x)
    c = x - x.mean(axis=0)
    r = np.linalg.norm(c, axis=1)
    hist_c = np.zeros(13)
    hist_r = np.zeros(8)
    for i in range(n):
        d = np.linalg.norm(x - x[i], axis=1)
        d[i] = 1e9
        hist_c[min(int((d < 1.4).sum()), 12)] += 1.0
        hist_r[min(int(r[i] / (r.max() + 1e-12) * 8), 7)] += 1.0
    return np.concatenate([hist_c / n, hist_r / n])


def niche_of(ind, pop_desc, thr=None):
    if thr is None:
        thr = DESPER
    best, bestd = 0, 1e9
    for k, d in enumerate(pop_desc):
        v = float(np.abs(d - ind).sum())
        if v < bestd:
            best, bestd = k, v
    return best if bestd < thr else len(pop_desc)


def seeds_for(n, rng):
    out = []
    rec = load_record(n)
    if rec is not None:
        out.append(("record", rec.copy()))
    for tag, fn in (("mackay", mackay_fragment), ("deca", deca_fragment)):
        try:
            out.append((tag, fn(n, rng)))
        except Exception:
            pass
    out.append(("fcc", lattice_seed(n, rng)))
    out.append(("rand", random_soft_sphere(n, rng)))
    return out


def crossover(a, b, rng):
    """Uniform Cartesian crossover — deliberately motif-agnostic so discordant
    parents (different funnels) can assemble novel cores."""
    mask = rng.random(len(a)) < 0.5
    return np.where(mask, a, b).copy()


def mutate(x, rng, scale=0.15):
    y = x.copy()
    k = rng.integers(1, max(2, len(y) // 4))
    idx = rng.choice(len(y), size=k, replace=False)
    y[idx] += rng.normal(0.0, scale, size=(k, 3))
    return y


def mini_bh(x0, rng, steps, T=0.15, scale=0.4):
    """Basin-hopping relay with an injected start structure."""
    x = np.array(x0, dtype=np.float64)
    x, E = lbfgs_relax(x, _E, _g)
    for _ in range(steps):
        y = x + rng.normal(0.0, scale, size=x.shape)
        yr, Ey = lbfgs_relax(y, _E, _g)
        if Ey < E or rng.random() < np.exp((E - Ey) / T):
            x, E = yr, Ey
    return x, E


def run_prey(n, seed, steps):
    rng = np.random.default_rng(seed)
    rec = load_record(n)
    record_E = float(_E(rec)) if rec is not None else None
    pop = []
    descs = []
    for tag, x in seeds_for(n, rng):
        xr, Er = lbfgs_relax(x, _E, _g)
        pop.append(xr)
        descs.append(descriptor(xr))
    # top up with random-sphere relaxations for population size
    while len(pop) < POP:
        xr, Er = lbfgs_relax(random_soft_sphere(n, rng), _E, _g)
        pop.append(xr)
        descs.append(descriptor(xr))

    best_E = min(_E(p) for p in pop)
    niches_seen = set()
    log(f"prey N={n} seed={seed}: pop={len(pop)} E0_best={best_E:.6f} "
        f"record={record_E}")

    for gen in range(GENS):
        Es = [float(_E(p)) for p in pop]
        # fitness sharing: penalise crowded niches
        niche_id = [niche_of(d, descs, DESPER) for d in descs]
        counts = {}
        for k in niche_id:
            counts[k] = counts.get(k, 0) + 1
        shared = [Es[i] / max(1.0, counts.get(niche_id[i], 1)) for i in range(POP)]
        order = np.argsort(shared)
        new_pop, new_descs = [], []
        # elites: keep best per niche
        for k in set(niche_id):
            idxs = [i for i in range(POP) if niche_id[i] == k]
            elites = sorted(idxs, key=lambda i: Es[i])[:2]
            for i in elites:
                new_pop.append(pop[i])
                new_descs.append(descs[i])
        # cross-niche mating
        while len(new_pop) < POP:
            a = int(order[rng.integers(0, max(1, POP // 2))])
            b = a
            while b == a:
                b = int(order[rng.integers(0, POP)])
            if niche_id[a] == niche_id[b]:
                continue
            child = crossover(pop[a], pop[b], rng)
            child = mutate(child, rng)
            child, Ec = lbfgs_relax(child, _E, _g)
            new_pop.append(child)
            new_descs.append(descriptor(child))
        pop, descs = new_pop[:POP], new_descs[:POP]
        niches_seen.update(set(niche_of(d, descs, DESPER) for d in descs))
        best_E = min(best_E, min(_E(p) for p in pop))
        log(f"  gen {gen}: best={best_E:.6f} niches={len(niches_seen)}")

    # relay: mini basin-hopping from the best individual of each niche
    final = {}
    niches = {}
    for p in pop:
        niches.setdefault(tuple(descriptor(p)), []).append(p)
    for d, members in niches.items():
        xb = min(members, key=lambda p: _E(p))
        xr, Er = mini_bh(xb, rng, steps)
        final[d] = Er
        best_E = min(best_E, Er)
        if record_E is not None and Er < record_E - MARGIN:
            log(f"  *** BEAT record at N={n}: {Er:.6f} < {record_E:.6f}")
            xyz = os.path.join(CAND, f"niching_ga_LJ{n}.xyz")
            os.makedirs(os.path.dirname(xyz), exist_ok=True)
            with open(xyz, "w") as fh:
                fh.write(f"{n}\nniching GA candidate (front D)\n")
                for p in xr:
                    fh.write(f"LJ {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}\n")

    gap = best_E - record_E if record_E is not None else None
    return {"n": n, "seed": seed, "best": best_E, "record": record_E,
            "gap": gap, "beaten": record_E is not None and
            best_E < record_E - MARGIN, "niches": len(niches_seen)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prey", type=int, nargs="+", default=list(PREY))
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()

    results = {}
    if os.path.exists(RESULTS):
        results = json.load(open(RESULTS))
    for n in args.prey:
        for s in (args.seed, args.seed + 1):
            key = f"{n}_{s}"
            if key in results:
                log(f"skip {key} (done)")
                continue
            r = run_prey(n, s, args.steps)
            results[key] = r
            json.dump(results, open(RESULTS, "w"), indent=1)
            log(f"prey N={n} seed={s}: best={r['best']:.6f} "
                f"gap={r['gap']:.2e} beaten={r['beaten']}")
    beaten = [k for k, r in results.items() if r.get("beaten")]
    log(f"DONE: {len(results)} runs, beaten={len(beaten)} {beaten}")


if __name__ == "__main__":
    main()
