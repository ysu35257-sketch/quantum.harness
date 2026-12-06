"""LJ cluster core: energy, analytic gradient, local minimizer (from scratch).

Lennard-Jones potential in reduced units (epsilon = sigma = 1):
    E = 4 * sum_{i<j} [ (1/r_ij)^12 - (1/r_ij)^6 ]

Everything here is implemented from scratch (no scipy.optimize dependency
for the minimizer, per challenge code rules).
"""
import numpy as np

__all__ = ["lj_energy", "lj_gradient", "lj_energy_grad", "lbfgs_relax"]


def _pair_terms(x):
    """(E, grad, r2) for configuration x: (N,3) array, float64."""
    diff = x[:, None, :] - x[None, :, :]          # (N,N,3)
    r2 = np.einsum("ijk,ijk->ij", diff, diff)     # (N,N)
    np.fill_diagonal(r2, np.inf)                  # exclude self pairs
    with np.errstate(over="ignore", divide="ignore"):
        inv_r2 = 1.0 / r2
        inv_r6 = inv_r2 ** 3
        inv_r12 = inv_r6 ** 2
    iu = np.triu_indices(x.shape[0], k=1)
    E = float(4.0 * (inv_r12 - inv_r6)[iu].sum())
    # dE/dx_i = sum_j u'(r_ij) * (x_i - x_j) / r_ij,
    # u'(r)/r = 24 r^-7 (1 - 2 r^-6) = 24 inv_r6 (1 - 2 inv_r6) inv_r2
    u_prime_over_r = 24.0 * inv_r6 * (1.0 - 2.0 * inv_r6) * inv_r2
    g = np.einsum("ij,ijk->ik", u_prime_over_r, diff)
    return E, g, r2


def lj_energy(x):
    E, _, _ = _pair_terms(np.asarray(x, dtype=np.float64))
    return E


def lj_gradient(x):
    _, g, _ = _pair_terms(np.asarray(x, dtype=np.float64))
    return g


def lj_energy_grad(x):
    E, g, _ = _pair_terms(np.asarray(x, dtype=np.float64))
    return E, g


def _armijo(f, x, g, d, step=1.0, c=1e-4, rho=0.5, min_step=1e-14):
    """Backtracking Armijo line search along d from x."""
    fx = f(x)
    slope = float(np.dot(g.ravel(), d.ravel()))
    if slope > 0:  # safeguard: fall back to steepest descent
        d = -g
        slope = -float(np.dot(g.ravel(), g.ravel()))
    s = step
    for _ in range(60):
        xn = x + s * d
        fn = f(xn)
        if np.isfinite(fn) and fn <= fx + c * s * slope:
            return xn, fn
        s *= rho
        if s < min_step:
            return xn, fn
    return xn, fn


def _lbfgs_once(x0, f, g, maxiter=300, gtol=1e-10, m=10):
    """One L-BFGS run with two-loop recursion + Armijo backtracking."""
    x = np.array(x0, dtype=np.float64)
    E = f(x)
    grad = g(x)
    S, Y, RHO = [], [], []
    niter = 0
    while niter < maxiter:
        gnorm = float(np.linalg.norm(grad))
        if gnorm <= gtol:
            break
        # two-loop recursion
        q = grad.copy()
        alphas = []
        for i in range(len(S) - 1, -1, -1):
            a = float(np.dot(S[i].ravel(), q.ravel())) * RHO[i]
            q -= a * Y[i]
            alphas.append(a)
        if S:
            sy = float(np.dot(S[-1].ravel(), Y[-1].ravel()))
            yy = float(np.dot(Y[-1].ravel(), Y[-1].ravel()))
            q *= sy / max(yy, 1e-30)
        for i, a in zip(range(len(S)), reversed(alphas)):
            b = float(np.dot(Y[i].ravel(), q.ravel())) * RHO[i]
            q += (a - b) * S[i]
        d = -q
        x_new, E_new = _armijo(f, x, grad, d, step=1.0)
        grad_new = g(x_new)
        s_vec = x_new - x
        y_vec = grad_new - grad
        sy = float(np.dot(s_vec.ravel(), y_vec.ravel()))
        if sy > 1e-14 * (np.linalg.norm(s_vec) * np.linalg.norm(y_vec) + 1e-30):
            S.append(s_vec)
            Y.append(y_vec)
            RHO.append(1.0 / sy)
            if len(S) > m:
                S.pop(0)
                Y.pop(0)
                RHO.pop(0)
        x, E, grad = x_new, E_new, grad_new
        niter += 1
    return x, float(E), niter, float(np.linalg.norm(grad))


def lbfgs_relax(x0, f, g, maxiter=300, gtol=1e-10):
    """L-BFGS local relaxation with a few restarts (best-energy tracking)."""
    x = np.array(x0, dtype=np.float64)
    best_x, best_E = x.copy(), f(x)
    for _ in range(3):
        x, E, _, gnorm = _lbfgs_once(x, f, g, maxiter=maxiter, gtol=gtol)
        if E < best_E:
            best_E, best_x = float(E), x.copy()
        grad = g(x)
        if gnorm <= gtol:
            break
        # small steepest-descent kick if converged prematurely
        gnorm = float(np.linalg.norm(grad))
        if gnorm > 0:
            x = x - 1e-3 * grad / gnorm
    return best_x, best_E
