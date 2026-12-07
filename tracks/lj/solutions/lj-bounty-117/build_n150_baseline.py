"""Build the N>150 external baseline (Nankai/Shao LJ151-309 table).

Fetches the published energy table + point coordinates, parses them, and
independently recomputes every structure's LJ energy in pure Python
double precision (no optimizer code path). Accepted as prey only if the
recomputed energy matches the published value within 1e-4.

Output: .knowledge/lj-clusters/n150_baseline.json
        {"N": {"energy": E, "recomputed": E2, "delta": |E-E2|, "file": path}}
"""
import json
import math
import os
import re
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
RAW = os.path.join(REPO, ".knowledge", "lj-clusters", "n150_raw")
HTML = os.path.join(RAW, "LJ151-309.html")
OUT = os.path.join(REPO, ".knowledge", "lj-clusters", "n150_baseline.json")
URL = "https://chinfo.nankai.edu.cn/chmm/pubmats/LJ/LJ151-309.html"


def fetch_html():
    if os.path.exists(HTML) and os.path.getsize(HTML) > 5000:
        with open(HTML, "r", encoding="utf-8-sig") as fh:
            return fh.read()
    print("fetching", URL)
    with urllib.request.urlopen(URL, timeout=60) as fh:
        txt = fh.read().decode("utf-8", "replace")
    with open(HTML, "w", encoding="utf-8") as fh:
        fh.write(txt)
    return txt


def parse_table(html):
    """Parse the two-column N/Energy table -> {N: E}."""
    rec = {}
    for m in re.finditer(
            r'href="LJ151-309/(\d+)\.TXT">(\d+)</a>\s+(-?\d+\.\d+)', html):
        n = int(m.group(2))
        e = float(m.group(3))
        if n not in rec:
            rec[n] = e
    return rec


def lj_energy_pure(x):
    """Pure-Python double-precision LJ energy (independent of ljcore)."""
    n = len(x)
    e = 0.0
    for i in range(n):
        xi, yi, zi = x[i]
        for j in range(i + 1, n):
            dx = xi - x[j][0]
            dy = yi - x[j][1]
            dz = zi - x[j][2]
            r2 = dx * dx + dy * dy + dz * dz
            inv6 = (1.0 / r2) ** 3
            e += 4.0 * (inv6 * inv6 - inv6)
    return e


def read_points(path):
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
    return pts


def main():
    html = fetch_html()
    table = parse_table(html)
    print(f"parsed {len(table)} entries from published table")
    out = {}
    bad = []
    for n in sorted(table):
        path = os.path.join(RAW, "LJ151-309", f"{n}.TXT")
        if not os.path.exists(path):
            bad.append((n, "missing point file"))
            continue
        pts = read_points(path)
        if len(pts) != n:
            bad.append((n, f"atom count {len(pts)} != {n}"))
            continue
        e_pub = table[n]
        e_rec = lj_energy_pure(pts)
        delta = abs(e_pub - e_rec)
        out[str(n)] = {"energy": e_pub, "recomputed": e_rec, "delta": delta,
                       "file": path}
        if delta > 1e-4:
            bad.append((n, f"delta {delta:.2e} > 1e-4"))
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    ok = len(out) - len(bad)
    print(f"verified {ok}/{len(table)} structures (delta <= 1e-4)")
    if bad:
        print("REJECTED:", bad[:10])
    return 0 if ok == len(table) else 1


if __name__ == "__main__":
    sys.exit(main())
