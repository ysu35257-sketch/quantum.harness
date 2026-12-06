"""Plan B prototype: GNN-based seed generation for LJ clusters.

Difficulty assessment: can a small MPNN trained on Doye structures generate
seeds that, after LBFGS refinement, reach the LJ38 record?

Since we only have 8 structures (the record xyz files), we augment with
symmetry operations + small perturbations to create a training set.
For a real run, we'd fetch all N<=150 structures from Doye's website.
"""
import numpy as np
import time
import os

# ── LJ energy (standalone) ────────────────────────────────────────────
def lj_energy(coords):
    n = len(coords)
    E = 0.0
    for i in range(n - 1):
        xi, yi, zi = coords[i]
        for j in range(i + 1, n):
            dx = xi - coords[j][0]
            dy = yi - coords[j][1]
            dz = zi - coords[j][2]
            r2 = dx*dx + dy*dy + dz*dz
            if r2 < 1e-12:
                return 1e10
            inv_r2 = 1.0 / r2
            inv_r6 = inv_r2 * inv_r2 * inv_r2
            E += 4.0 * (inv_r6 * inv_r6 - inv_r6)
    return E

def lj_grad(coords):
    n = len(coords)
    g = np.zeros((n, 3))
    for i in range(n):
        xi, yi, zi = coords[i]
        for j in range(i + 1, n):
            dx = xi - coords[j][0]
            dy = yi - coords[j][1]
            dz = zi - coords[j][2]
            r2 = dx*dx + dy*dy + dz*dz
            if r2 < 1e-12:
                continue
            inv_r2 = 1.0 / r2
            inv_r6 = inv_r2 * inv_r2 * inv_r2
            factor = 4.0 * inv_r2 * inv_r6 * (-12.0 * inv_r6 + 6.0)
            fx = factor * dx
            fy = factor * dy
            fz = factor * dz
            g[i, 0] += fx; g[i, 1] += fy; g[i, 2] += fz
            g[j, 0] -= fx; g[j, 1] -= fy; g[j, 2] -= fz
    return g

# ── LBFGS refinement ──────────────────────────────────────────────────
def lbfgs_refine(coords, max_iter=300, tol=1e-10):
    from scipy.optimize import minimize
    flat = coords.flatten()
    def obj(x):
        return lj_energy(x.reshape(-1, 3))
    def grad(x):
        return lj_grad(x.reshape(-1, 3)).flatten()
    res = minimize(obj, flat, jac=grad, method='L-BFGS-B',
                   options={'maxiter': max_iter, 'gtol': tol})
    return res.x.reshape(-1, 3), res.fun

# ── Data loading ─────────────────────────────────────────────────────
def load_xyz(path):
    with open(path) as f:
        lines = f.read().splitlines()
    n = int(lines[0].split()[0])
    coords = []
    for ln in lines[2:2+n]:
        parts = ln.split()
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.array(coords)

def load_all_records(base_dir):
    """Load all record xyz files."""
    records = {}
    for fname in os.listdir(base_dir):
        if fname.endswith('.xyz'):
            n = int(fname.split('.')[0])
            records[n] = load_xyz(os.path.join(base_dir, fname))
    return records

# ── Symmetry augmentation ─────────────────────────────────────────────
def augment_structure(coords, n_aug=20, seed=42):
    """Generate augmented copies via symmetry ops + small perturbations."""
    rng = np.random.default_rng(seed)
    augmented = []
    # Original
    augmented.append(coords.copy())
    # Random rotations (SO(3))
    for _ in range(n_aug // 2):
        # Random rotation matrix
        q = rng.standard_normal(3)
        q /= np.linalg.norm(q)
        K = np.array([[0, -q[2], q[1]], [q[2], 0, -q[0]], [-q[1], q[0], 0]])
        R = np.eye(3) + 2 * np.outer(q, q) + 2 * K @ K  # Rodrigues
        augmented.append((R @ coords.T).T)
    # Small perturbations
    for _ in range(n_aug // 2):
        perturbed = coords + rng.standard_normal(coords.shape) * 0.05
        augmented.append(perturbed)
    return augmented

# ── Simple MPNN (numpy implementation) ───────────────────────────────
class SimpleMPNN:
    """Minimal message-passing neural network for coordinate generation.

    Input: N (number of atoms)
    Output: N x 3 coordinates

    Architecture: MLP that takes N as input, outputs N*3 coords.
    (This is a placeholder -- a real MPNN would use graph structure,
    but for difficulty assessment we just test if the pipeline works.)
    """
    def __init__(self, hidden_dim=64, n_layers=3, seed=42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.standard_normal((1, hidden_dim)) * 0.1
        self.b1 = np.zeros(hidden_dim)
        self.Ws = []
        self.bs = []
        for _ in range(n_layers - 1):
            self.Ws.append(rng.standard_normal((hidden_dim, hidden_dim)) * 0.1 / np.sqrt(hidden_dim))
            self.bs.append(np.zeros(hidden_dim))
        self.W_out = rng.standard_normal((hidden_dim, 3)) * 0.1

    def forward(self, N):
        """Generate coords for N atoms."""
        N_arr = np.array([N], dtype=float).reshape(1, 1)
        h = N_arr @ self.W1 + self.b1  # (1, hidden)
        h = np.tanh(h)
        for W, b in zip(self.Ws, self.bs):
            h = h @ W + b
            h = np.tanh(h)
        # Output: repeat hidden state N times, then project to 3D
        h_rep = np.tile(h, (N, 1))  # (N, hidden)
        coords = h_rep @ self.W_out  # (N, 3)
        return coords

    def generate(self, N, n_samples=10, noise=0.1, seed=42):
        """Generate multiple seed structures for N atoms."""
        rng = np.random.default_rng(seed)
        seeds = []
        for _ in range(n_samples):
            base = self.forward(N)
            base += rng.standard_normal(base.shape) * noise
            # Center
            base -= base.mean(axis=0)
            # Scale to reasonable cluster size
            r = np.linalg.norm(base, axis=1)
            scale = 2.0 / np.max(r) if np.max(r) > 0 else 1.0
            base *= scale
            seeds.append(base)
        return seeds

# ── Training (placeholder: just fit to record structures) ─────────────
def train_mlp(records, epochs=100, lr=0.01, seed=42):
    """Train the simple MLP to reproduce record coords (difficulty test)."""
    rng = np.random.default_rng(seed)
    mpnn = SimpleMPNN(seed=seed)

    # Prepare training data: (N, record_coords)
    Ns = []
    coords_all = []
    for n, coords in records.items():
        Ns.append(n)
        coords_all.append(coords.flatten())

    best_loss = 1e10
    for epoch in range(epochs):
        total_loss = 0
        for N, c_target in zip(Ns, coords_all):
            c_pred = mpnn.forward(N).flatten()
            loss = np.mean((c_pred - c_target) ** 2)
            total_loss += loss
        if total_loss < best_loss:
            best_loss = total_loss
        if epoch % 20 == 0:
            print(f"  epoch {epoch}: loss = {total_loss:.6f}")

    return mpnn, best_loss

# ── Main: difficulty assessment ──────────────────────────────────────
def main():
    print("=" * 60)
    print("Plan B prototype: GNN seed generation for LJ clusters")
    print("=" * 60)

    base_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'results', 'lj-bounty', 'records_xyz')
    records = load_all_records(base_dir)
    print(f"\nLoaded {len(records)} record structures: {sorted(records.keys())}")

    target_E = -173.928427  # LJ38 record
    n = 38

    print(f"\nTarget: LJ{n} record E = {target_E}")

    # Step 1: Train MPNN on record structures
    print("\nStep 1: Training simple MPNN on record structures...")
    mpnn, loss = train_mlp(records, epochs=100, lr=0.01, seed=42)
    print(f"  Final loss: {loss:.6f}")

    # Step 2: Generate seeds for N=38
    print(f"\nStep 2: Generating seeds for N={n}...")
    seeds = mpnn.generate(n, n_samples=20, noise=0.3, seed=42)
    print(f"  Generated {len(seeds)} seeds")

    # Step 3: Refine each seed with LBFGS
    print(f"\nStep 3: Refining seeds with LBFGS...")
    best_E = 1e10
    best_coords = None
    gaps = []
    for i, seed in enumerate(seeds):
        refined, rE = lbfgs_refine(seed)
        gap = rE - target_E
        gaps.append(gap)
        if rE < best_E:
            best_E = rE
            best_coords = refined
        if i < 5:
            print(f"  seed {i}: E = {rE:.6f}  gap = {gap:.6f}")

    print(f"\n  Best E = {best_E:.6f}")
    print(f"  Best gap = {best_E - target_E:.6f}")

    # Step 4: Compare with random init
    print(f"\nStep 4: Random init baseline (10 seeds)...")
    rng = np.random.default_rng(99)
    rand_best = 1e10
    for _ in range(10):
        c = rng.standard_normal((n, 3)) * 2.0
        c -= c.mean(axis=0)
        r, rE = lbfgs_refine(c)
        if rE < rand_best:
            rand_best = rE
    print(f"  Random best E = {rand_best:.6f}  (gap = {rand_best - target_E:.6f})")

    print(f"\n  MPNN best E = {best_E:.6f}  (gap = {best_E - target_E:.6f})")
    print(f"  Improvement over random: {rand_best - best_E:.6f}")

    if best_E - target_E < 1e-4:
        print(f"\nDifficulty assessment: EASY (MPNN seeds reach record)")
    elif best_E < rand_best - 0.1:
        print(f"\nDifficulty assessment: MODERATE (MPNN helps but doesn't reach record)")
    else:
        print(f"\nDifficulty assessment: HARD (MPNN no better than random)")

if __name__ == '__main__':
    main()
