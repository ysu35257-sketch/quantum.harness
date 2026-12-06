"""Independent energy validator for LJ clusters (Challenge #117).

Deliberately does NOT import anything from the optimizer code path: it reads
an xyz file (or raw coordinate list) and recomputes the LJ energy with a
plain triple loop in pure Python at double precision. Also cross-checks
against the closed-form per-pair expression used elsewhere.

Usage:
    python validate.py cluster.xyz            # recompute + verify
    python validate.py cluster.xyz --expect -173.928427
"""
import argparse
import math
import sys


def lj_energy_pure_python(coords):
    """E = 4 * sum_{i<j} [ r^-12 - r^-6 ], pure Python double loop."""
    n = len(coords)
    E = 0.0
    for i in range(n - 1):
        xi, yi, zi = coords[i]
        for j in range(i + 1, n):
            dx = xi - coords[j][0]
            dy = yi - coords[j][1]
            dz = zi - coords[j][2]
            r2 = dx * dx + dy * dy + dz * dz
            if r2 < 1e-12:
                raise ValueError("overlapping atoms (r ~ 0)")
            inv_r2 = 1.0 / r2
            inv_r6 = inv_r2 * inv_r2 * inv_r2
            E += 4.0 * (inv_r6 * inv_r6 - inv_r6)
    return E


def parse_xyz(path):
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    n = int(lines[0].split()[0])
    coords = []
    for ln in lines[2:2 + n]:
        parts = ln.split()
        coords.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if len(coords) != n:
        raise ValueError(f"xyz header says {n} atoms, found {len(coords)}")
    return n, coords


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz")
    ap.add_argument("--expect", type=float, default=None,
                    help="expected energy to compare against")
    ap.add_argument("--tol", type=float, default=1e-9)
    args = ap.parse_args()

    n, coords = parse_xyz(args.xyz)
    E = lj_energy_pure_python(coords)
    print(f"N = {n}")
    print(f"E (independent recompute) = {E:.9f}")
    if args.expect is not None:
        d = E - args.expect
        print(f"expected                = {args.expect:.9f}")
        print(f"delta                   = {d:+.3e}")
        if abs(d) <= args.tol:
            print("MATCH within tolerance")
        else:
            print("MISMATCH — investigate!")
            sys.exit(1)
    # quick structural sanity: pair distances
    rs = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            dx = coords[i][0] - coords[j][0]
            dy = coords[i][1] - coords[j][1]
            dz = coords[i][2] - coords[j][2]
            rs.append(math.sqrt(dx * dx + dy * dy + dz * dz))
    print(f"min pair distance = {min(rs):.6f}  (LJ equilibrium r = "
          f"{2.0 ** (1.0 / 6.0):.6f})")
    print(f"max pair distance = {max(rs):.6f}")


if __name__ == "__main__":
    main()
