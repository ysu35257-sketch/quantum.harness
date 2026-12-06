"""Campaign v2 for challenge #117: record-chasing on deceptive LJ sizes.

Three complementary probes per prey N (all locally computed, from scratch):

1. `rsBH`  — record-seeded basin-hopping: perturb the PUBLISHED record
   structure with small kicks, relax, Metropolis on minima energies.
   Tests whether a lower minimum hides inside the record funnel's
   neighbourhood (the standard record-breaking recipe).
2. `bigkick` — large-scale kicks from the record (scale 0.8-1.4) that can
   jump OUT of the record funnel into other structure families
   (icosahedral / decahedral / fcc competition), then relax.
3. `rsMH` — record-seeded minima-hopping with reheat escapes.

Every run logs: timestamp, seed, method, full convergence trajectory,
best coordinates (saved as xyz). Results are merged per N and compared
against the Doye record with a strict >1e-6 margin.
"""
import argparse
import datetime as dt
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
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
REC_DIR = os.path.join(RES, "lj-bounty", "records_xyz")
os.makedirs(REC_DIR, exist_ok=True)

PREY = [38, 75, 76, 77, 98, 102, 103, 104]
MARGIN = 1e-6  # strict-beat margin over numerical noise


def load_record(n):
    path = os.path.join(REC_DIR, f"{n}.xyz")
    if not os.path.exists(path):
        raw = open(os.path.join(KB, "points", f"{n}.xyz")).read().split()
        x = np.array([float(v) for v in raw]).reshape(n, 3)
        with open(path, "w") as fh:
            fh.write(f"{n}\nrecord structure (converted from Doye points)\n")
            for row in x:
                fh.write(f"Ar {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}\n")
        return x
    return np.loadtxt(path, skiprows=2, usecols=(1, 2, 3))


def bh_from_record(args):
    """Record-seeded basin-hopping (small kicks, stays in funnel)."""
    n, seed, scale, steps, T = args
    rng = np.random.default_rng(seed)
    x0 = load_record(n)
    x, E = lbfgs_relax(x0, lambda q: lj_energy_grad(q)[0],
                       lambda q: lj_energy_grad(q)[1], gtol=1e-8)
    best_x, best_E = x.copy(), E
    hist = [(0, E)]
    sc = scale
    for step in range(1, steps + 1):
        T_cur = T * (1.0 - 0.4 * step / steps) + 0.01
        cand = best_x + sc * rng.normal(size=best_x.shape)
        cand, E_c = lbfgs_relax(cand, lambda q: lj_energy_grad(q)[0],
                                lambda q: lj_energy_grad(q)[1], gtol=1e-8)
        dE = E_c - best_E
        if dE < 0 or rng.random() < np.exp(-dE / max(T_cur, 1e-6)):
            best_x, best_E = cand, E_c
        sc = float(np.clip(sc * (1.1 if dE < 0 else 0.92), 0.03, 0.8))
        hist.append((step, best_E))
    return n, seed, "rsBH", best_E, best_x, hist


def big_kick_from_record(args):
    """Large kicks from the record: escape the record funnel entirely."""
    n, seed, scale, steps = args
    rng = np.random.default_rng(seed)
    x0 = load_record(n)
    best_x, best_E = x0.copy(), lj_energy_grad(x0)[0]
    hist = [(0, best_E)]
    for step in range(1, steps + 1):
        cand = best_x + scale * rng.normal(size=best_x.shape)
        cand, E_c = lbfgs_relax(cand, lambda q: lj_energy_grad(q)[0],
                                lambda q: lj_energy_grad(q)[1], gtol=1e-8)
        if E_c < best_E:
            best_x, best_E = cand, E_c
        hist.append((step, best_E))
    return n, seed, "bigkick", best_E, best_x, hist


def minima_hopping_from_record(args):
    """Record-seeded minima-hopping with reheat."""
    n, seed, steps, T0 = args
    rng = np.random.default_rng(seed)
    x0 = load_record(n)
    x, E = lbfgs_relax(x0, lambda q: lj_energy_grad(q)[0],
                       lambda q: lj_energy_grad(q)[1], gtol=1e-8)
    best_x, best_E = x.copy(), E
    hist = [(0, E)]
    T, stuck = T0, 0
    for step in range(1, steps + 1):
        cand = x + 0.35 * rng.normal(size=x.shape)
        cand, E_c = lbfgs_relax(cand, lambda q: lj_energy_grad(q)[0],
                                lambda q: lj_energy_grad(q)[1], gtol=1e-8)
        if E_c <= E:
            x, E = cand, E_c
            stuck = 0
            if E_c < best_E:
                best_x, best_E = cand.copy(), E_c
        else:
            if rng.random() < np.exp(-(E_c - E) / T):
                x, E = cand, E_c
            else:
                stuck += 1
                if stuck > 20:
                    x = best_x + 0.8 * rng.normal(size=best_x.shape)
                    x, E = lbfgs_relax(x, lambda q: lj_energy_grad(q)[0],
                                       lambda q: lj_energy_grad(q)[1],
                                       gtol=1e-8)
                    stuck = 0
        T = max(T0 * (1.0 - step / (2 * steps)), 0.02)
        hist.append((step, best_E))
    return n, seed, "rsMH", best_E, best_x, hist


def run_job(job):
    kind = job[0]
    if kind == "rsBH":
        return bh_from_record(job[1:])
    if kind == "bigkick":
        return big_kick_from_record(job[1:])
    return minima_hopping_from_record(job[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n-list", type=str, default="38,75,76,77,98,102,103,104")
    args = ap.parse_args()
    ns = [int(s) for s in args.n_list.split(",")]

    records = json.load(open(os.path.join(KB, "doye_records.json")))
    jobs = []
    for n in ns:
        for s in range(args.seeds):
            jobs.append(("rsBH", n, 9000 + n * 100 + s, 0.15, args.steps, 0.06))
            jobs.append(("rsBH", n, 9500 + n * 100 + s, 0.35, args.steps, 0.06))
            jobs.append(("bigkick", n, 9700 + n * 100 + s, 1.0, args.steps))
            jobs.append(("rsMH", n, 9800 + n * 100 + s, args.steps, 0.25))
    print(f"campaign v2: {len(jobs)} jobs, {args.workers} workers, "
          f"{len(ns)} prey sizes, {args.steps} steps/job")

    t0 = time.time()
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    runlog = open(os.path.join(RES, f"campaign_v2_{ts}.log"), "w")
    with mp.Pool(args.workers) as pool:
        for i, (n, seed, method, E, x, hist) in enumerate(
                pool.imap_unordered(run_job, jobs)):
            runlog.write(f"[{dt.datetime.now().isoformat(timespec='seconds')}] "
                         f"N={n} seed={seed} method={method} E={E:.9f}\n")
            runlog.flush()
            rec = records[str(n)]
            beat = E < rec - MARGIN
            tag = " *** NEW RECORD ***" if beat else ""
            if (i + 1) % 20 == 0 or beat:
                print(f"  [{i+1}/{len(jobs)}] N={n} {method} seed={seed} "
                      f"E={E:.9f} (record {rec:.6f}){tag}")
            if beat:
                fn = os.path.join(RES, "lj-bounty", "beats",
                                  f"N{n}_{method}_s{seed}.xyz")
                os.makedirs(os.path.dirname(fn), exist_ok=True)
                with open(fn, "w") as fh:
                    fh.write(f"{n}\nbeat structure E={E:.9f} seed={seed} "
                             f"method={method} ts={ts}\n")
                    for row in x:
                        fh.write(f"Ar {row[0]:.10f} {row[1]:.10f} "
                                 f"{row[2]:.10f}\n")
    runlog.close()

    # merge results per N
    summary = {}
    for line in open(os.path.join(RES, f"campaign_v2_{ts}.log")):
        parts = line.split()
        n = int(parts[1][1:]); method = parts[4]
        E = float(parts[6])
        summary.setdefault(n, {}).setdefault(method, []).append(E)
    out = {"timestamp": ts, "seeds": args.seeds, "steps": args.steps,
           "wall_seconds": time.time() - t0, "margin": MARGIN, "per_n": {}}
    for n in ns:
        per = summary.get(n, {})
        best = min((v[0] for v in per.values()), default=None)
        rec = records[str(n)]
        out["per_n"][n] = {
            "record": rec,
            "best_found": best,
            "delta": (best - rec) if best is not None else None,
            "beat": best is not None and best < rec - MARGIN,
            "by_method": {k: f"{min(v):.9f}" for k, v in per.items()},
        }
        print(f"N={n}: best={best:.9f} record={rec:.6f} "
              f"delta={best-rec:+.6f} beat={best < rec - MARGIN}")
    with open(os.path.join(RES, f"campaign_v2_{ts}.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"done in {time.time()-t0:.0f}s -> campaign_v2_{ts}.json")


if __name__ == "__main__":
    main()
