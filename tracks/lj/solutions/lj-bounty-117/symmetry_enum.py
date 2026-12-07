"""Phase-3 exhaustive closure: deterministic symmetry/motif enumeration.

Fronts D (niching GA) and EF (eigenvector following) both sampled the
record neighbourhood; this script closes it DETERMINISTICALLY: for each
prey N, enumerate one canonical structure per plausible structural family
(no GA selection, no RNG in structure generation), relax each with
L-BFGS, then run a short basin-hopping relay on the best non-record
structures. If any family beats record - 1e-6 -> candidate xyz.

Families (canonical fillings, deterministic order):
  mackay_canonical : Mackay icosahedral shells filled vertex->edge->face
  anti_mackay      : anti-Mackay overlayer (face-first surface decoration)
  deca             : Marks/Ino decahedral pentagonal-ring stack
  fcc_cubo         : compact fcc lattice fragment (cuboctahedron family;
                     the N=38 record family)
  sc_compact       : compact simple-cubic fragment
  record           : sanity reference (must return the record itself)

Usage:
  python symmetry_enum.py --prey 38 75 76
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
    deca_fragment, _icosa_vertices, lattice_seed, mackay_fragment,
    random_soft_sphere)

RECORDS_XYZ = os.path.join(REPO, "tracks", "lj", "results", "lj-bounty",
                           "records_xyz")
CAND = os.path.join(REPO, "tracks", "lj", "results", "lj-bounty",
                    "records_xyz_candidates")
OUTDIR = os.path.join(HERE, "results")
RESULTS = os.path.join(OUTDIR, "symmetry_enum_results.json")

MARGIN = 1e-6
BH_STEPS = 10


def log(msg):
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


_E = lambda x: lj_energy_grad(x)[0]
_g = lambda x: lj_energy_grad(x)[1]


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


def _shell_sites(order="vertex"):
    """Third-shell candidate sites of a Mackay icosahedron (unit directions).

    order = 'vertex' -> vertices first, then edge midpoints, then face
    centers (canonical Mackay filling); 'face' -> face centers first
    (anti-Mackay overlayer).
    """
    verts = _icosa_vertices()
    d1 = float(np.linalg.norm(verts[0] - verts[1]))  # edge length
    # shell radii: vertex caps sit at r = 1 + 2*d1 (two bonds along a
    # vertex direction); edge/face caps solve the quadratic for d1 bonds
    def cap_sites(dirs, radius):
        out = []
        cos_half = float(np.dot(verts[0], verts[1]))
        m_dot = np.sqrt((1.0 + cos_half) / 2.0)
        a, b, c = 1.0, -2.0 * m_dot, 1.0 - d1 ** 2
        r_cap = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
        for u in dirs:
            out.append(np.asarray(u, dtype=float) * r_cap)
        return out

    # face centers: centroids of the 20 faces
    d = np.linalg.norm(verts[:, None, :] - verts[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    edge = d.min()
    faces = []
    n = len(verts)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(d[i, j] - edge) > 1e-6:
                continue
            for k in range(j + 1, n):
                if (abs(d[i, k] - edge) < 1e-6
                        and abs(d[j, k] - edge) < 1e-6):
                    faces.append((i, j, k))
    face_dirs = [verts[i] + verts[j] + verts[k]
                 for i, j, k in faces]
    face_dirs = [f / np.linalg.norm(f) for f in face_dirs]

    groups = {"vertex": [verts, None, None],
              "face": [face_dirs, None, None]}
    # edge midpoints of the icosahedron (30)
    edge_dirs = []
    for i in range(n):
        for j in range(i + 1, n):
            if abs(d[i, j] - edge) < 1e-6:
                s = verts[i] + verts[j]
                edge_dirs.append(s / np.linalg.norm(s))
    groups["vertex"][1] = edge_dirs
    groups["face"][1] = verts
    groups["vertex"][2] = face_dirs
    groups["face"][2] = edge_dirs

    seq = groups[order]
    sites = []
    for g in seq:
        if g is None:
            continue
        sites.extend(cap_sites(g, None))
    return np.array(sites), d1


def _fill_third_shell(n, order="vertex"):
    """Complete 55-atom Mackay icosahedron + canonical partial third shell."""
    verts = _icosa_vertices()
    d1 = float(np.linalg.norm(verts[0] - verts[1]))
    core = np.vstack([[np.zeros(3)], verts])            # 13
    # second shell: 12 vertex caps + 30 edge caps (42) -> 55 total
    sites2, _ = _shell_sites(order="vertex")
    kept2 = []
    for p in sites2[:42]:
        if all(np.linalg.norm(p - q) >= 0.9 for q in kept2):
            kept2.append(p)
    x = np.vstack([core, np.array(kept2)])              # 55
    if n <= 55:
        return x[:n]
    third, _ = _shell_sites(order=order)
    need = n - 55
    kept3 = []
    base = np.vstack([core, np.array(kept2)])  # 55-atom structure so far
    for p in third[:120]:
        if len(kept3) >= need:
            break
        # check against EVERY existing atom (core + 2nd shell + kept3),
        # not just kept3 — otherwise overlapping atoms -> NaN energy
        if np.min(np.linalg.norm(base - p, axis=1)) >= 0.85 and \
           all(np.linalg.norm(p - q) >= 0.85 for q in kept3):
            kept3.append(p)
            base = np.vstack([base, p])
    if len(kept3) < need:  # last resort: compact random fill
        extra = random_soft_sphere(n - 55 - len(kept3),
                                   np.random.default_rng(1),
                                   radius=1.8, min_dist=0.85)
        kept3 = np.vstack([np.array(kept3), extra]) \
            if kept3 else extra
    return np.vstack([x, np.array(kept3[:need])])[:n]


def families_for(n):
    """Deterministic candidate structures, one per structural family."""
    out = []
    rec = load_record(n)
    if rec is not None:
        out.append(("record", rec.copy()))
    out.append(("mackay_canonical",
                _fill_third_shell(n, order="vertex")))
    out.append(("anti_mackay", _fill_third_shell(n, order="face")))
    try:
        out.append(("deca", deca_fragment(n, np.random.default_rng(2))))
    except Exception:
        pass
    out.append(("fcc_cubo", lattice_seed(n, np.random.default_rng(3))))
    out.append(("sc_compact", lattice_seed(n, np.random.default_rng(4),
                                           lattice="sc")))
    return out


def mini_bh(x0, rng, steps, T=0.15, scale=0.4):
    x = np.array(x0, dtype=np.float64)
    x, E = lbfgs_relax(x, _E, _g)
    for _ in range(steps):
        y = x + rng.normal(0.0, scale, size=x.shape)
        yr, Ey = lbfgs_relax(y, _E, _g)
        if Ey < E or rng.random() < np.exp((E - Ey) / T):
            x, E = yr, Ey
    return x, E


def run_prey(n):
    rec = load_record(n)
    record_E = float(_E(rec)) if rec is not None else None
    rng = np.random.default_rng(20261208)
    rows = []
    best_E, best_tag = None, None
    for tag, x0 in families_for(n):
        xr, Er = lbfgs_relax(x0, _E, _g, gtol=1e-9)
        if not np.isfinite(Er):  # degenerate family (overlaps etc.) -> skip
            log(f"  N={n} {tag:14s} E=INVALID (skipped)")
            continue
        rows.append({"family": tag, "E": Er})
        if best_E is None or Er < best_E:
            best_E, best_tag = Er, tag
        log(f"  N={n} {tag:14s} E={Er:.6f}")
    # short BH relay on the best non-record structure (family escape)
    relay_E = best_E
    if best_tag != "record" and record_E is not None:
        xr, Er = mini_bh(next(x for t, x in families_for(n)
                             if t == best_tag), rng, BH_STEPS)
        relay_E = min(best_E, Er)
        log(f"  N={n} BH relay on {best_tag}: E={relay_E:.6f}")
    gap = relay_E - record_E if record_E is not None else None
    beaten = record_E is not None and relay_E < record_E - MARGIN
    if beaten:
        xyz = os.path.join(CAND, f"symmetry_enum_LJ{n}.xyz")
        os.makedirs(os.path.dirname(xyz), exist_ok=True)
        with open(xyz, "w") as fh:
            fh.write(f"{n}\nsymmetry/motif enumeration candidate\n")
            for p in xr:
                fh.write(f"LJ {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}\n")
        log(f"  *** BEAT record at N={n}: {relay_E:.6f} < {record_E:.6f}")
    return {"n": n, "record": record_E, "best": relay_E, "gap": gap,
            "beaten": beaten, "best_family": best_tag, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prey", type=int, nargs="+",
                    default=[38, 75, 76, 77, 98, 102, 103, 104])
    args = ap.parse_args()
    results = {}
    if os.path.exists(RESULTS):
        results = json.load(open(RESULTS))
    for n in args.prey:
        if str(n) in results:
            log(f"skip N={n} (done)")
            continue
        log(f"prey N={n}: deterministic motif/symmetry enumeration")
        results[str(n)] = run_prey(n)
        json.dump(results, open(RESULTS, "w"), indent=1)
    beaten = [v["n"] for v in results.values() if v.get("beaten")]
    log(f"DONE: {len(results)} prey, beaten={beaten}")


if __name__ == "__main__":
    main()
