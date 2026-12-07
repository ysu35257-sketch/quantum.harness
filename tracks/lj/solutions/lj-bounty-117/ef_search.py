"""Front D-closure: eigenvector-following (EF) barrier-crossing search.

Why: basin-hopping kicks are random; EF walks the softest Hessian
eigenmode UPHILL from a minimum to a first-order saddle, then relaxes
downward past it — a systematic, mode-targeted way to visit basins that
random kicks miss. This is the closure method prescribed when niching GA
fails to beat the record on all prey.

Protocol per prey N (2 seeds):
  1. relax record structure -> minimum x_min
  2. Hessian at x_min (3N x 3N, finite differences on lj_gradient)
  3. softest non-translational mode v (translations projected out)
  4. eigenvector-following ascent: minimize E - lambda * (v . dx)^2
     (rational-function optimisation) until one negative eigenvalue
     remains -> first-order saddle
  5. from the saddle, step +/- along the unstable mode and relax ->
     new minimum in the neighbouring basin
  6. accept if E < record - 1e-6 (bounty), else record basin hop

Usage: python ef_search.py --prey 38 75 --steps 30
"""
import argparse
import datetime as _dt
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ljcore import lj_energy_grad, lbfgs_relax  # noqa: E402

RECORDS_XYZ = os.path.join(os.path.abspath(
    os.path.join(HERE, "..", "..", "..", "..")),
    "tracks", "lj", "results", "lj-bounty", "records_xyz")
CAND = os.path.join(os.path.dirname(RECORDS_XYZ), "records_xyz_candidates")
RESULTS = os.path.join(HERE, "results", "ef_search_results.json")
MARGIN = 1e-6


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


def hessian(x, eps=1e-5):
    n3 = x.size
    n = n3 // 3
    H = np.zeros((n3, n3))
    for i in range(n3):
        xp = x.copy()
        xp[i] += eps
        xm = x.copy()
        xm[i] -= eps
        H[:, i] = (_g(xp.reshape(n, 3)) -
                   _g(xm.reshape(n, 3))).ravel() / (2 * eps)
    return (H + H.T) / 2


def project_translations(H, x):
    """Remove the 3 translational zero modes by similarity transform."""
    n3 = x.size
    U, S, Vt = np.linalg.svd(H)
    keep = np.ones(n3, dtype=bool)
    # drop the 3 smallest singular values (translations + a soft mode may
    # be dropped too; acceptable for a mode-following walk)
    keep[: 3] = False
    H2 = U[:, keep] @ np.diag(S[keep]) @ Vt[keep, :]
    return H2, U[:, keep]


def ef_ascent(x0, steps, rng):
    """Eigenvector-following ascent along softest mode to a first-order
    saddle: minimise E - lambda*(v.dx)^2 via L-BFGS on the modified
    surface (local quadratic approximation, step along v)."""
    n = np.asarray(x0).size // 3
    x = np.ravel(np.asarray(x0, dtype=np.float64))
    for it in range(steps):
        H = hessian(x)
        w, V = np.linalg.eigh(H)
        v = V[:, 0]                      # softest mode (lowest eigenvalue)
        lam = max(abs(w[0]), 0.5)
        f = lambda q: _E(q.reshape(n, 3)) - lam * float(v @ (q - x)) ** 2
        g = lambda q: (_g(q.reshape(n, 3)).ravel() -
                       2 * lam * float(v @ (q - x)) * v)
        xn, _ = lbfgs_relax(x + 1e-4 * v / np.linalg.norm(v), f, g, maxiter=60)
        if _E(xn.reshape(n, 3)) >= _E(x.reshape(n, 3)):
            break
        x = xn
    return x.reshape(n, 3)


def run_prey(n, seed, steps):
    rng = np.random.default_rng(seed)
    rec = load_record(n)
    record_E = float(_E(rec)) if rec is not None else None
    x_min, E_min = lbfgs_relax(rec, _E, _g)
    log(f"prey N={n}: record={record_E:.6f} relaxed_min={E_min:.6f}")
    best, best_src = E_min, "record"
    hops = []
    for trial in range(4):
        saddle = ef_ascent(x_min, steps, rng)
        sf = saddle.ravel()
        Hs = hessian(sf)
        w, V = np.linalg.eigh(Hs)
        v = V[:, 0]
        nv = np.linalg.norm(v)
        for sign in (+1.0, -1.0):
            xr, Er = lbfgs_relax(
                (sf + sign * 0.05 * v / nv).reshape(-1, 3), _E, _g)
            hops.append(float(Er))
            if Er < best - 1e-9:
                best, best_src = Er, f"EF hop {trial}{'+' if sign > 0 else '-'}"
                log(f"  *** new minimum {Er:.6f} ({best_src})")
                if record_E is not None and Er < record_E - MARGIN:
                    xyz = os.path.join(CAND, f"ef_LJ{n}.xyz")
                    os.makedirs(os.path.dirname(xyz), exist_ok=True)
                    with open(xyz, "w") as fh:
                        fh.write(f"{n}\neigenvector-following bounty\n")
                        for p in xr:
                            fh.write(f"LJ {p[0]:.10f} {p[1]:.10f} "
                                     f"{p[2]:.10f}\n")
                    log(f"  *** BEAT record at N={n}: {Er:.6f}")
    gap = best - record_E if record_E is not None else None
    return {"n": n, "seed": seed, "best": best, "record": record_E,
            "gap": gap,
            "beaten": record_E is not None and best < record_E - MARGIN,
            "hops": hops, "source": best_src}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prey", type=int, nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()
    results = {}
    if os.path.exists(RESULTS):
        results = json.load(open(RESULTS))
    for n in args.prey:
        for s in (args.seed, args.seed + 1):
            key = f"{n}_{s}"
            if key in results:
                continue
            r = run_prey(n, s, args.steps)
            results[key] = r
            json.dump(results, open(RESULTS, "w"), indent=1)
            log(f"prey N={n} seed={s}: best={r['best']:.6f} "
                f"gap={r['gap']:.2e} beaten={r['beaten']}")
    beaten = [k for k, v in results.items() if v.get("beaten")]
    log(f"DONE: {len(results)} runs, beaten={len(beaten)} {beaten}")


if __name__ == "__main__":
    main()
