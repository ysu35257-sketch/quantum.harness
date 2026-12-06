"""Targeted campaign for N=38: the record is an fcc truncated octahedron
(Oh) hidden in a narrow funnel away from the dominant icosahedral one.
Strategy: BH seeded from many randomly-oriented fcc lattice fragments
(small perturbations stay in the fcc funnel), plus DE on lattice-seeded
population, plus lattice-seeded minima-hopping."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimizers import basin_hopping, minima_hopping, differential_evolution
from ljcore import lj_energy_grad, lbfgs_relax
from structures import lattice_seed

RECORD = -173.928427
N = 38
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)


def main():
    t0 = time.time()
    results = {}
    # Phase 1: BH from lattice seeds, small perturbation (stay in fcc funnel)
    for s in range(32):
        x, E, h = basin_hopping(N, 5000 + s, steps=250, T=0.08,
                                scale=0.25, seed_mode="lattice")
        results[f"bh_lat/s{s}"] = E
        if E < RECORD - 1e-9:
            print(f"NEW RECORD at bh_lat/s{s}: {E:.9f}")
            with open(os.path.join(OUT, "LJ38_NEW_RECORD.xyz"), "w") as fh:
                fh.write(f"{N} atoms\nE={E:.9f} bh_lat seed={s}\n")
                for xi in x:
                    fh.write(f"LJ {xi[0]:.10f} {xi[1]:.10f} {xi[2]:.10f}\n")
    print(f"phase1 done {time.time()-t0:.0f}s best={min(results.values()):.6f}")
    # Phase 2: DE with lattice-seeded population
    x, E, h = differential_evolution(N, 777, pop=20, gens=20,
                                     relax_maxiter=150)
    results["de/s777"] = E
    print(f"phase2 done {time.time()-t0:.0f}s best={min(results.values()):.6f}")
    # Phase 3: minima-hopping from lattice seeds
    for s in range(16):
        x, E, h = minima_hopping(N, 6000 + s, steps=250, T0=0.15,
                                 scale0=0.3)
        results[f"mh/s{s}"] = E
    print(f"phase3 done {time.time()-t0:.0f}s best={min(results.values()):.6f}")
    with open(os.path.join(OUT, "campaign_38.json"), "w") as fh:
        json.dump({"record": RECORD, "best": min(results.values()),
                   "beaten": min(results.values()) < RECORD - 1e-9,
                   "per_run": results, "wall": time.time() - t0}, fh,
                  indent=2)
    print(f"campaign N=38 done: best={min(results.values()):.9f} "
          f"record={RECORD} beaten={min(results.values()) < RECORD - 1e-9}")


if __name__ == "__main__":
    main()
