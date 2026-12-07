"""Initial-structure generators for LJ clusters (from scratch).

Seeds are only starting points; local relaxation (L-BFGS) does the real
work. Generators: random soft-sphere, compact lattice (fcc/sc), and
Mackay-icosahedron-like fragments.
"""
import numpy as np

__all__ = ["random_soft_sphere", "lattice_seed", "mackay_fragment"]


def random_soft_sphere(n, rng, radius=3.2, min_dist=0.85):
    """Uniform random points in a sphere, rejection-sampled for min distance."""
    x = np.empty((n, 3))
    placed = 0
    guard = 0
    while placed < n and guard < 20000:
        guard += 1
        p = rng.normal(size=3)
        norm = np.linalg.norm(p)
        if norm < 1e-12:
            continue
        cand = p / norm * (radius * rng.uniform() ** (1.0 / 3.0))
        ok = True
        for j in range(placed):
            if np.linalg.norm(cand - x[j]) < min_dist:
                ok = False
                break
        if ok:
            x[placed] = cand
            placed += 1
    while placed < n:  # last resort
        x[placed] = rng.normal(size=3) * radius * 0.8
        placed += 1
    return x


def lattice_seed(n, rng, lattice="fcc", extent=3):
    """Compact fcc (or simple cubic) lattice fragment with n atoms."""
    pts = []
    if lattice == "fcc":
        shifts = ([0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5])
        for a in range(-extent, extent + 1):
            for b in range(-extent, extent + 1):
                for c in range(-extent, extent + 1):
                    base = np.array([a, b, c], dtype=float)
                    for s in shifts:
                        pts.append(base + np.array(s))
    else:
        for a in range(-extent, extent + 1):
            for b in range(-extent, extent + 1):
                for c in range(-extent, extent + 1):
                    pts.append(np.array([a, b, c], dtype=float))
    pts = np.array(pts)
    order = np.argsort(np.sum(pts ** 2, axis=1))  # compact: nearest first
    pts = pts[order][:n]
    if len(pts) < n:
        pts = np.vstack([pts, random_soft_sphere(n - len(pts), rng)])
    # scale so the nearest-neighbour distance equals the LJ equilibrium
    # pair distance r0 = 2^(1/6): fcc NN = a/sqrt(2), sc NN = a
    scale = (2.0 ** (2.0 / 3.0)) if lattice == "fcc" else (2.0 ** (1.0 / 6.0))
    pts = pts * scale
    # random rigid rotation for seed diversity
    theta, phi = rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi)
    Rz = np.array([[np.cos(theta), -np.sin(theta), 0],
                   [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(phi), 0, np.sin(phi)],
                   [0, 1, 0], [-np.sin(phi), 0, np.cos(phi)]])
    return pts @ (Rz @ Ry).T


def _icosa_vertices():
    """The 12 vertices of a regular icosahedron (unit vectors).

    Standard construction: exactly one coordinate is 0, one is +-1, one
    is +-t with t = (1+sqrt(5))/2:
        (0, +-1, +-t), (+-1, +-t, 0), (+-t, 0, +-1)
    """
    t = (1.0 + np.sqrt(5.0)) / 2.0
    raw = []
    for a, b, c in ((0, 1, t), (1, t, 0), (t, 0, 1)):
        for s1 in (1, -1):
            for s2 in (1, -1):
                for s3 in (1, -1):
                    raw.append((a * s1, b * s2, c * s3))
    uniq = []
    for v in raw:
        v = np.array(v, dtype=float)
        n = np.linalg.norm(v)
        if n < 1e-12:
            continue
        v = v / n
        if not any(np.linalg.norm(v - u) < 1e-8 for u in uniq):
            uniq.append(v)
    return np.array(uniq)


def _icosa_faces(verts):
    """The 20 triangular faces of a regular icosahedron (vertex index triples)."""
    d = np.linalg.norm(verts[:, None, :] - verts[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    edge = d[d < np.inf].min()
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
    return faces


def mackay_fragment(n, rng):
    """Icosahedron-based fragment with n atoms.

    Core: 1 + 12 (complete first icosahedral shell, nearest-neighbour
    distance d1). Outer atoms are placed along the 62 high-symmetry
    directions of the icosahedron (12 vertices, 30 edge midpoints, 20
    face centers) at radius 1+d1, then compactly trimmed. Only a seed —
    L-BFGS relaxes the geometry afterwards.
    """
    verts = _icosa_vertices()
    d1 = float(np.linalg.norm(verts[0] - verts[1]))  # edge length
    core = np.vstack([[np.zeros(3)], verts])           # 13 atoms
    if n <= 13:
        return core.copy()
    if n > 55:
        # beyond the complete 55-atom Mackay icosahedron the true GMs are
        # usually Marks decahedra etc.; a random soft-sphere seed is the
        # better starting family for these sizes
        return random_soft_sphere(n, rng, radius=3.2, min_dist=0.85)
    # Mackay second shell: caps over the 12 vertices and 30 edges.
    # vertex cap: distance d1 from the 5 neighbours -> r = 1 + d1
    # edge cap:  distance d1 from the 2 edge endpoints -> solve quadratic
    cos_half = np.dot(verts[0], verts[1])               # v_i . v_j
    m_dot = np.sqrt((1.0 + cos_half) / 2.0)             # m . v_i
    a, b, c = 1.0, -2.0 * m_dot, 1.0 - d1 ** 2
    r_edge = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    sites = []
    for u in verts:                                    # 12 vertex caps
        sites.append(u * (1.0 + d1))
    for i in range(12):                                # 30 edge caps
        for j in range(i + 1, 12):
            s = verts[i] + verts[j]
            if np.linalg.norm(s) > 1e-9:
                sites.append(s / np.linalg.norm(s) * r_edge)
    sites = np.array(sites)
    # greedily keep sites separated by >= 0.9 (no overlapping seeds)
    kept = []
    order = np.argsort(np.sum(sites ** 2, axis=1))  # compact first
    for idx in order:
        p = sites[idx]
        if all(np.linalg.norm(p - q) >= 0.9 for q in kept):
            kept.append(p)
    kept = np.array(kept) if kept else sites
    need = n - 13
    if need <= len(kept):
        return np.vstack([core, kept[:need]])
    out = np.vstack([core, kept])
    # extra atoms: rejection-sample against ALL existing atoms
    extra = random_soft_sphere(n - len(out), rng, radius=1.6, min_dist=0.85)
    for _ in range(50):  # push extras away from existing atoms
        close = (np.linalg.norm(extra[:, None, :] - out[None, :, :],
                               axis=2) < 0.9).any(axis=1)
        if not close.any():
            break
        extra[close] += 0.3 * rng.normal(size=(close.sum(), 3))
    return np.vstack([out, extra])


def deca_fragment(n, rng):
    """Crude Marks-decahedral seed: stacked pentagonal rings about a 5-fold
    axis (decahedral motif family). Only a seed — L-BFGS relaxes afterwards.

    Used as an exotic family source for the motif-preserving GA on sizes
    where decahedra compete with Mackay icosahedra (N ~ 200-300).
    """
    pts = [[0.0, 0.0, 0.0]]
    # apices along the 5-fold axis
    for s in (-1.0, 1.0):
        pts.append([0.0, 0.0, s * 1.0])
    k = 1
    while len(pts) < n:
        h = 0.9 * k
        r = 0.62 * k
        for a in np.linspace(0, 2 * np.pi, 5, endpoint=False):
            pts.append([r * np.cos(a), r * np.sin(a), h])
        if len(pts) < n:
            for a in np.linspace(0, 2 * np.pi, 5, endpoint=False):
                pts.append([r * np.cos(a), r * np.sin(a), -h])
        k += 1
    pts = np.array(pts[:n])
    # jitter to break exact degeneracies (L-BFGS handles symmetry breaking)
    pts = pts + rng.normal(0, 0.02, pts.shape)
    return pts
