"""Global optimizers for LJ clusters (from scratch): BH, MH, DE, SA.

All optimizers share the same interface:
    optimize(n, seed, ...) -> (x_best, E_best, history)
where history is a list of (step, E) tuples for the convergence log.
"""
import numpy as np

from ljcore import lj_energy_grad, lbfgs_relax
from structures import random_soft_sphere, lattice_seed, mackay_fragment

__all__ = ["basin_hopping", "minima_hopping", "differential_evolution",
           "simulated_annealing", "optimize_portfolio"]


def _perturb(x, rng, scale):
    """Random Gaussian displacement of all atoms."""
    return x + scale * rng.normal(size=x.shape)


def basin_hopping(n, seed, steps=400, T=0.15, scale=0.4, seed_mode="mixed",
                  lattice="fcc", relax_maxiter=200):
    """Basin-hopping: perturb + local relax + Metropolis on minima energies."""
    rng = np.random.default_rng(seed)
    if seed_mode == "random":
        x = random_soft_sphere(n, rng)
    elif seed_mode == "mackay":
        x = mackay_fragment(n, rng)
    elif seed_mode == "lattice":
        x = lattice_seed(n, rng, lattice=lattice)
    else:  # mixed: alternate generator families across restarts
        fam = rng.integers(0, 3)
        if fam == 0:
            x = random_soft_sphere(n, rng)
        elif fam == 1:
            x = mackay_fragment(n, rng)
        else:
            x = lattice_seed(n, rng, lattice=lattice)
    x, E = lbfgs_relax(x, lambda q: lj_energy_grad(q)[0],
                       lambda q: lj_energy_grad(q)[1], maxiter=relax_maxiter, gtol=1e-8)
    history = [(0, E)]
    best_x, best_E = x.copy(), E
    T_eff = T
    for step in range(1, steps + 1):
        # temperature schedule: slow cooling
        T_eff = T * (1.0 - 0.5 * step / steps) + 0.02
        cand = _perturb(x, rng, scale)
        cand, E_c = lbfgs_relax(cand, lambda q: lj_energy_grad(q)[0],
                                lambda q: lj_energy_grad(q)[1],
                                maxiter=relax_maxiter, gtol=1e-8)
        dE = E_c - E
        if dE < 0 or rng.random() < np.exp(-dE / max(T_eff, 1e-6)):
            x, E = cand, E_c
            if E_c < best_E:
                best_x, best_E = cand.copy(), E_c
        # adaptive step size
        scale = float(np.clip(scale * (1.1 if dE < 0 else 0.9), 0.05, 1.2))
        history.append((step, best_E))
    return best_x, best_E, history


def minima_hopping(n, seed, steps=400, T0=0.4, scale0=0.5, seed_mode="mixed"):
    """Minima-hopping style: kick from current minimum, relax, accept with
    soft-sphere-like criterion (accept if lower than last minimum, or random
    escape when stuck)."""
    rng = np.random.default_rng(seed)
    fam = rng.integers(0, 3)
    if fam == 0:
        x = random_soft_sphere(n, rng)
    elif fam == 1:
        x = mackay_fragment(n, rng)
    else:
        x = lattice_seed(n, rng)
    x, E = lbfgs_relax(x, lambda q: lj_energy_grad(q)[0],
                       lambda q: lj_energy_grad(q)[1], gtol=1e-8)
    history = [(0, E)]
    best_x, best_E = x.copy(), E
    scale, T = scale0, T0
    stuck = 0
    for step in range(1, steps + 1):
        cand = _perturb(x, rng, scale)
        cand, E_c = lbfgs_relax(cand, lambda q: lj_energy_grad(q)[0],
                                lambda q: lj_energy_grad(q)[1], gtol=1e-8)
        dE = E_c - E
        if dE <= 0:
            x, E = cand, E_c
            stuck = 0
            if E_c < best_E:
                best_x, best_E = cand.copy(), E_c
        else:
            # escape criterion: accept occasionally to leave the funnel
            p = np.exp(-dE / T)
            if rng.random() < p:
                x, E = cand, E_c
            else:
                stuck += 1
                if stuck > 25:  # reheat: bigger kick from best point
                    x = best_x + scale0 * 2.0 * rng.normal(size=best_x.shape)
                    x, E = lbfgs_relax(x, lambda q: lj_energy_grad(q)[0],
                                      lambda q: lj_energy_grad(q)[1], gtol=1e-8)
                    stuck = 0
        scale = float(np.clip(scale * (1.05 if dE > 0 else 0.95), 0.05, 1.5))
        T = max(T0 * (1.0 - step / (2 * steps)), 0.02)
        history.append((step, best_E))
    return best_x, best_E, history


def differential_evolution(n, seed, pop=24, gens=25, F=0.7, CR=0.9,
                           relax_maxiter=200):
    """DE on Cartesian coordinates with local relaxation of offspring."""
    rng = np.random.default_rng(seed)
    dim = 3 * n

    def make_x(v):
        return v.reshape(n, 3)

    def obj(v):
        x = make_x(v)
        x, E = lbfgs_relax(x, lambda q: lj_energy_grad(q)[0],
                           lambda q: lj_energy_grad(q)[1],
                           maxiter=relax_maxiter, gtol=1e-8)
        return E, x

    pop_x = []
    pop_E = []
    for _ in range(pop):
        fam = rng.integers(0, 3)
        if fam == 0:
            x0 = random_soft_sphere(n, rng)
        elif fam == 1:
            x0 = mackay_fragment(n, rng)
        else:
            x0 = lattice_seed(n, rng)
        x, E = lbfgs_relax(x0, lambda q: lj_energy_grad(q)[0],
                           lambda q: lj_energy_grad(q)[1], maxiter=relax_maxiter, gtol=1e-8)
        pop_x.append(x)
        pop_E.append(E)
    best_i = int(np.argmin(pop_E))
    best_x, best_E = pop_x[best_i].copy(), pop_E[best_i]
    history = [(0, best_E)]
    for g in range(1, gens + 1):
        for i in range(pop):
            idxs = [k for k in range(pop) if k != i]
            a, b, c = rng.choice(idxs, 3, replace=False)
            mutant = pop_x[a] + F * (pop_x[b] - pop_x[c])
            trial = pop_x[i].copy()
            mask = rng.random(dim) < CR
            trial[mask] = mutant.ravel()[mask]
            E_t, x_t = obj(trial.ravel())
            if E_t < pop_E[i]:
                pop_x[i], pop_E[i] = x_t, E_t
                if E_t < best_E:
                    best_x, best_E = x_t.copy(), E_t
        history.append((g, best_E))
    return best_x, best_E, history


def simulated_annealing(n, seed, steps=600, T0=1.0, Tmin=0.02,
                        scale0=0.6, seed_mode="mixed"):
    """SA with quench: Metropolis on instantaneous energies, periodic
    full local relaxation of the best-so-far point."""
    rng = np.random.default_rng(seed)
    fam = rng.integers(0, 3)
    if fam == 0:
        x = random_soft_sphere(n, rng)
    elif fam == 1:
        x = mackay_fragment(n, rng)
    else:
        x = lattice_seed(n, rng)
    E = lj_energy_grad(x)[0]
    history = [(0, E)]
    best_x, best_E = x.copy(), E
    for step in range(1, steps + 1):
        T = T0 * (Tmin / T0) ** (step / steps)
        cand = _perturb(x, rng, scale0 * (T / T0 + 0.1))
        E_c = lj_energy_grad(cand)[0]
        if E_c < E or rng.random() < np.exp(-(E_c - E) / T):
            x, E = cand, E_c
            if E_c < best_E:
                best_x, best_E = cand.copy(), E_c
        # periodic quench of best point
        if step % 100 == 0:
            qx, qE = lbfgs_relax(best_x, lambda q: lj_energy_grad(q)[0],
                                 lambda q: lj_energy_grad(q)[1], gtol=1e-8)
            if qE < best_E:
                best_x, best_E = qx, qE
        history.append((step, best_E))
    # final quench
    qx, qE = lbfgs_relax(best_x, lambda q: lj_energy_grad(q)[0],
                         lambda q: lj_energy_grad(q)[1], gtol=1e-8)
    if qE < best_E:
        best_x, best_E = qx, qE
    return best_x, best_E, history


METHODS = {
    "bh": basin_hopping,
    "mh": minima_hopping,
    "de": differential_evolution,
    "sa": simulated_annealing,
}


def optimize_portfolio(n, seeds, methods=("bh", "mh", "de", "sa"),
                       steps=400, workers=None):
    """Run a portfolio of methods x seeds; returns merged best result."""
    import multiprocessing as mp

    jobs = []
    for s in seeds:
        for m in methods:
            jobs.append((n, s, m, steps))
    if workers is None:
        workers = max(1, min(len(jobs), 20))
    with mp.Pool(workers) as pool:
        results = pool.starmap(_worker, jobs)
    xs, Es, hs = zip(*[(r[0], r[1], r[2]) for r in results])
    bi = int(np.argmin(Es))
    return xs[bi], Es[bi], list(hs[bi]), dict(zip(
        [f"{m}/s{s}" for s in seeds for m in methods], Es))


def _worker(n, seed, method, steps):
    x, E, h = METHODS[method](n, seed, steps=steps)
    return x, E, h
