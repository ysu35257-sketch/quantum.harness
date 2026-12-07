"""Front D closure: eigenvector following (EF) — systematic barrier crossing.

Diagnosis (phase 2/3): the record GM is the deepest attractor; every local
search (BH/MH/SA/DE, record-seeded rsBH, motif GA, niching GA) relaxes back
onto the record funnel. What local search cannot do is LEAVE the basin:
any perturbation slides back down. EF is the systematic way out:

  1. from a minimum, diagonalise the Hessian and follow the SOFTEST mode
     uphill (maximise E along that eigenvector, minimise in the orthogonal
     subspace) until a first-order saddle (g ~ 0, exactly one negative
     eigenvalue) is reached;
  2. step off the saddle along +/- the unstable mode and relax downhill —
     every minimum connected to the record basin through its LOWEST
     barrier is thereby enumerated;
  3. also climb from kicked copies of the record (1-5% kicks) to sample
     saddles beyond the softest-mode one.

If any descended minimum has E < record - 1e-6 it is a bounty candidate:
independent pure-Python double-precision recheck (validate.py) before
delivery to records_xyz_candidates/.

Usage:
  python eigenvector_following.py --prey 38 --kicks 2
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

from ljcore import lj_energy, lj_energy_grad, lj_gradient, lbfgs_relax  # noqa: E402

RECORDS_XYZ = os.path.join(REPO, "tracks", "lj", "results", "lj-bounty",
                           "records_xyz")
CAND = os.path.join(REPO, "tracks", "lj", "results", "lj-bounty",
                    "records_xyz_candidates")
OUTDIR = os.path.join(HERE, "results")
RESULTS = os.path.join(OUTDIR, "eigenvector_following_results.json")

MARGIN = 1e-6
GTOL = 1e-5          # saddle gradient tolerance
KICKS = (0.01, 0.03, 0.05)   # fractional kick sizes from record


def log(msg):
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    with open(os.path.join(HERE, "eigenvector_following.log"), "a") as fh:
        fh.write(line + "\n")


def _E(x):
    return lj_energy(x)


def _g(x):
    return lj_gradient(x)


def relax(x):
    return lbfgs_relax(x, _E, _g)[0]


def read_xyz(path):
    with open(path) as fh:
        lines = fh.read().splitlines()
    n = int(lines[0])
    coords = []
    for ln in lines[2:2 + n]:
        parts = ln.split()
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.array(coords, dtype=np.float64)


def lj_hessian(x):
    """Analytic 3N x 3N Hessian of the LJ potential (reduced units)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    H = np.zeros((3 * n, 3 * n))
    diff = x[:, None, :] - x[None, :, :]          # (N,N,3)
    r2 = np.einsum("ijk,ijk->ij", diff, diff)
    np.fill_diagonal(r2, np.inf)
    with np.errstate(over="ignore", divide="ignore"):
        inv_r2 = 1.0 / r2
        inv_r6 = inv_r2 ** 3
    iu = np.triu_indices(n, k=1)
    d = diff[iu]                                   # (pairs,3)
    i2 = inv_r2[iu]
    i6 = inv_r6[iu]
    # u''/r^2 = 24 inv6 inv2^2 (26 inv6 - 7);  u'/r = 24 inv6 (1-2 inv6) inv2
    upp = 24.0 * i6 * i2 * i2 * (26.0 * i6 - 7.0)
    upr = 24.0 * i6 * (1.0 - 2.0 * i6) * i2
    eye3 = np.eye(3)
    for a, (i, j) in enumerate(zip(*iu)):
        dv = d[a]
        uuu = upp[a] * np.outer(dv, dv)
        urr = upr[a] * (eye3 - np.outer(dv, dv) * i2[a])
        blk = uuu + urr
        H[3 * i:3 * i + 3, 3 * i:3 * i + 3] += blk
        H[3 * j:3 * j + 3, 3 * j:3 * j + 3] += blk
        H[3 * i:3 * i + 3, 3 * j:3 * j + 3] -= blk
        H[3 * j:3 * j + 3, 3 * i:3 * i + 3] -= blk
    return H


def _minimize_orth(x, v, maxiter=150):
    """Minimise E with the coordinate along flat unit vector v frozen."""
    y = np.asarray(x, dtype=np.float64).ravel()
    step = 0.05
    for _ in range(maxiter):
        E = lj_energy(y.reshape(-1, 3))
        g = lj_gradient(y.reshape(-1, 3)).ravel()
        gp = g - float(g @ v) * v                    # projected gradient
        if np.linalg.norm(gp) < 1e-9:
            break
        d = -gp
        d = d - float(d @ v) * v                     # keep step orthogonal
        s = step
        moved = False
        for _ in range(50):
            yn = y + s * d
            yn = yn - float((yn - y) @ v) * v        # freeze v-coordinate
            if np.isfinite(lj_energy(yn.reshape(-1, 3))) and \
                    lj_energy(yn.reshape(-1, 3)) < E:
                y = yn
                moved = True
                break
            s *= 0.5
        if not moved:
            break
        step = min(step * 1.3, 0.2)
    return y.reshape(-1, 3)


def ef_climb(x0, max_iter=120, s0=0.02):
    """Climb from minimum x0 along its softest mode to a first-order saddle.

    Returns (x_saddle, E_saddle, w_sorted, n_iter, status).
    """
    x = relax(x0)
    for it in range(max_iter):
        E, g = lj_energy_grad(x)
        w, V = np.linalg.eigh(lj_hessian(x))
        k = int(np.argmin(np.abs(w)))
        v = V[:, k]                                   # flat (3N,) unit mode
        # uphill move along v: backtracking from s0 until E increases
        s = s0
        E_up = E
        x_up = x.copy()
        for _ in range(40):
            x_up = x + (s * v).reshape(x.shape)
            E_up = lj_energy(x_up)
            if E_up > E:
                break
            s *= 0.5
            if s < 1e-13:
                break
        if E_up <= E:
            # already at a max along the softest mode -> saddle reached
            E_s, g_s = lj_energy_grad(x)
            w_s = np.linalg.eigvalsh(lj_hessian(x))
            return x, E_s, w_s, it, "saddle"
        # minimise in the orthogonal subspace (v frozen)
        x = _minimize_orth(x_up, v)
        # convergence test
        E2, g2 = lj_energy_grad(x)
        w2 = np.linalg.eigvalsh(lj_hessian(x))
        neg = int((w2 < 0).sum())
        if np.linalg.norm(g2) < GTOL and neg == 1:
            return x, E2, w2, it + 1, "saddle"
    E_s, g_s = lj_energy_grad(x)
    w_s = np.linalg.eigvalsh(lj_hessian(x))
    status = "saddle" if (np.linalg.norm(g_s) < GTOL and
                          int((w_s < 0).sum()) == 1) else "no-convergence"
    return x, E_s, w_s, max_iter, status


def ef_from(x0, record_E, tag):
    """Climb from x0, descend both sides of the saddle, return minima."""
    x_min = relax(x0)
    E_min = lj_energy(x_min)
    x_sd, E_sd, w_sd, n_it, status = ef_climb(x_min)
    out = {"start_E": E_min, "saddle_E": E_sd, "status": status,
           "n_iter": n_it, "neg_modes": int((w_sd < 0).sum()),
           "lambda_min": float(w_sd[0]) if len(w_sd) else None,
           "minima": []}
    if status != "saddle":
        return out
    w_sd, V = np.linalg.eigh(lj_hessian(x_sd))
    k = int(np.argmin(w_sd))                       # most negative = unstable
    v = V[:, k]
    for sign in (+1.0, -1.0):
        xr = relax(x_sd + (sign * 0.05 * v).reshape(x_sd.shape))
        Er = lj_energy(xr)
        out["minima"].append({"side": "+" if sign > 0 else "-",
                              "E": Er, "xyz": xr.tolist(),
                              "beaten": record_E is not None and
                              Er < record_E - MARGIN})
    return out


def run_prey(n, kicks, seed):
    rec_path = os.path.join(RECORDS_XYZ, f"{n}.xyz")
    x_rec = read_xyz(rec_path)
    E_rec = lj_energy(x_rec)
    rng = np.random.default_rng(seed)
    entry = {"n": n, "seed": seed, "record": E_rec, "starts": []}
    # 1) climb directly from the record minimum (lowest barrier)
    r = ef_from(x_rec, E_rec, "record")
    entry["starts"].append({"kind": "record", **r})
    # 2) climb from kicked copies (other saddles around the record basin)
    for frac in kicks:
        for trial in range(2):
            xk = x_rec.copy()
            disp = rng.normal(0, frac * float(np.mean(
                np.linalg.norm(x_rec, axis=1))), size=x_rec.shape)
            xk = xk + disp
            r = ef_from(xk, E_rec, f"kick{frac}")
            r["kind"] = f"kick{frac}_t{trial}"
            entry["starts"].append(r)
    best = min((m["E"] for s in entry["starts"] for m in s.get("minima", [])),
               default=None)
    entry["best_min"] = best
    entry["beaten"] = best is not None and best < E_rec - MARGIN
    if entry["beaten"]:
        # deliver candidate xyz (independent validate.py recheck still required)
        os.makedirs(CAND, exist_ok=True)
        for s in entry["starts"]:
            for m in s.get("minima", []):
                if m["E"] < E_rec - MARGIN:
                    xyz = os.path.join(
                        CAND, f"ef_LJ{n}_{s['kind']}_{m['side']}.xyz")
                    with open(xyz, "w") as fh:
                        fh.write(f"{n}\neigenvector-following candidate "
                                 f"(front D closure, {s['kind']} {m['side']})\n")
                        for p in m["xyz"]:
                            fh.write(f"Ar {p[0]:.10f} {p[1]:.10f} "
                                     f"{p[2]:.10f}\n")
                    entry.setdefault("candidates", []).append(xyz)
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prey", type=int, nargs="+",
                    default=[38, 75, 76, 77, 98, 102, 103, 104])
    ap.add_argument("--kicks", type=str, default="0.01,0.03,0.05")
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()
    kicks = [float(k) for k in args.kicks.split(",")]

    results = {}
    if os.path.exists(RESULTS):
        results = json.load(open(RESULTS))
    for n in args.prey:
        for s in (args.seed, args.seed + 1):
            key = f"{n}_{s}"
            if key in results:
                log(f"skip {key} (done)")
                continue
            log(f"prey N={n} seed={s}: EF (record + {len(kicks)*2} kicks)")
            r = run_prey(n, kicks, s)
            results[key] = r
            json.dump(results, open(RESULTS, "w"), indent=1)
            log(f"prey N={n} seed={s}: best_min={r['best_min']} "
                f"record={r['record']:.9f} beaten={r['beaten']}")
    beaten = [k for k, r in results.items() if r.get("beaten")]
    log(f"DONE: {len(results)} runs, beaten={len(beaten)} {beaten}")


if __name__ == "__main__":
    main()
