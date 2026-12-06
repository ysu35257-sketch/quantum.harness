"""Record-seeded campaign: perturb the PUBLISHED record structures and
re-relax. If a lower minimum hides in a neighbouring funnel, basin-hopping
from the record seed finds it. This is the standard recipe for attempting
record-breaking on LJ clusters (the record funnel is known; explore around
it thoroughly)."""
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ljcore import lj_energy_grad, lbfgs_relax  # noqa: E402

KB = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..",
                                  ".knowledge", "lj-clusters"))
PREY = [38, 75, 76, 77, 98, 102, 103, 104]


def load_record(n):
    raw = open(os.path.join(KB, "points", f"{n}.xyz")).read().split()
    return np.array([float(x) for x in raw]).reshape(n, 3)


def bh_from_record(args):
    n, seed, scale, steps, T = args
    rng = np.random.default_rng(seed)
    x0 = load_record(n)
    x = x0 + scale * rng.normal(size=x0.shape)
    x, E = lbfgs_relax(x, lambda q: lj_energy_grad(q)[0],
                       lambda q: lj_energy_grad(q)[1], gtol=1e-8)
    best_x, best_E = x, E
    T_cur = T
    sc = scale
    for step in range(1, steps + 1):
        T_cur = T * (1.0 - 0.4 * step / steps) + 0.01
        cand = best_x + sc * rng.normal(size=best_x.shape)
        cand, E_c = lbfgs_relax(cand, lambda q: lj_energy_grad(q)[0],
                                lambda q: lj_energy_grad(q)[1], gtol=1e-8)
        if E_c < best_E:
            best_x, best_E = cand, E_c
        sc = float(np.clip(sc * (1.1 if E_c < best_E else 0.92), 0.03, 0.8))
    return n, seed, best_E, best_x


def main():
    t0 = time.time()
    jobs = []
    for n in PREY:
        for s in range(24):
            for scale in (0.15, 0.35):
                jobs.append((n, 9000 + n * 100 + s, scale, 220, 0.06))
    with mp.Pool(8) as pool:
        results = pool.map(bh_from_record, jobs)
    by_n = {}
    for n, seed, E, x in results:
        by_n.setdefault(n, []).append((E, x, seed))
    summary = {}
    for n, runs in by_n.items():
        runs.sort(key=lambda r: r[0])
        summary[n] = {"best": runs[0][0], "record": None, "n_runs": len(runs),
                      "best_seed": runs[0][2]}
        print(f"N={n}: best={runs[0][0]:.9f} (run {runs[0][2]})")
    with open(os.path.join(HERE, "results", "campaign_record_seeded.json"),
              "w") as fh:
        json.dump({"wall": time.time() - t0, "per_n": summary}, fh, indent=2)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
