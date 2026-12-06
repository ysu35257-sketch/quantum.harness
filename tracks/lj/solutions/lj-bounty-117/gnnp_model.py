"""MPNN generative seed model for LJ clusters (paths 2+3).

Architecture (from scratch, torch only — no torch-geometric):
  - Nodes: atoms. Node features = relative coords (to centroid) + motif
    embedding (path 3: conditioning on (N, motif)).
  - Edges: k-nearest-neighbour graph (k=8), features = relative coords.
  - L message-passing layers; per-atom output = 3-dim coordinate update.
  - The model predicts coordinates; loss = LJ energy of prediction
    (path 2: energy-weighted objective, backprop through the analytic
    LJ formula implemented in torch) + lambda * MSE to target structure
    (regularizer so geometry stays physical).

Training data: full Doye table (148 records + 8 icosahedral variants),
3000 symmetry-augmented samples (rotations + perturbations).
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ljcore import lj_energy as np_lj_energy

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
DATASET = os.path.join(REPO, ".knowledge", "lj-clusters", "doye_full", "dataset.json")

MOTIFS = ["mix", "fcc", "deca", "icosa"]
MOTIF_EMBED_DIM = 8
K_NEIGHBORS = 8
N_LAYERS = 4
HIDDEN = 128


def torch_lj_energy(x):
    """Differentiable LJ energy (torch). x: (B, N, 3)."""
    diff = x[:, :, None, :] - x[:, None, :, :]        # (B,N,N,3)
    B, N, _ = x.shape
    r2 = (diff * diff).sum(-1)                        # (B,N,N)
    r2.diagonal(dim1=1, dim2=2).fill_(np.inf)
    inv_r2 = 1.0 / r2
    inv_r6 = inv_r2 ** 3
    inv_r12 = inv_r6 ** 2
    mask = torch.triu(torch.ones(N, N, dtype=torch.bool, device=r2.device), diagonal=1)
    E = 4.0 * ((inv_r12 - inv_r6) * mask[None]).sum(dim=(1, 2))
    return E


def kNN_graph(x):
    """k-NN edges (vectorized). x: (B,N,3) -> (src,dst,ef) each (B,N,k)."""
    B, N, _ = x.shape
    k = min(K_NEIGHBORS, N - 1)
    dist = torch.cdist(x, x)
    dist.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    _, dst = torch.topk(-dist, k=k, dim=-1)          # (B,N,k)
    src = torch.arange(N, device=x.device)[None, :, None].expand(B, N, k)
    x_exp = x.unsqueeze(2).expand(B, N, k, 3)        # dim1 = N, dim2 = k
    d_idx = dst.unsqueeze(-1).expand(B, N, k, 3)
    s_idx = src.unsqueeze(-1).expand(B, N, k, 3)
    ef = x_exp.gather(1, d_idx) - x_exp.gather(1, s_idx)   # (B,N,k,3)
    return src, dst, ef


class MPNNSeed(nn.Module):
    """Condition on (N, motif); input noisy coords; output refined coords."""

    def __init__(self, n_max=160, hidden=HIDDEN, n_layers=N_LAYERS,
                 motif_dim=MOTIF_EMBED_DIM, k=K_NEIGHBORS):
        super().__init__()
        self.n_max, self.hidden, self.n_layers, self.k = n_max, hidden, n_layers, k
        self.motif_dim = motif_dim
        self.motif_emb = nn.Embedding(len(MOTIFS), motif_dim)
        self.pos_emb = nn.Embedding(n_max + 1, 8)     # N conditioning
        self.coord_in = nn.Linear(3 + motif_dim + 8, hidden)
        self.ef_proj = nn.Linear(3, hidden)
        self.msg = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden))
        self.upd = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden))
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 3))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x, n, motif_id, iters=3):
        """x: (B,N,3) noisy coords; n: (B,) atom counts; motif_id: (B,).
        Returns refined coords (B,N,3)."""
        B, N, _ = x.shape
        x = self._center(x)
        motif = self.motif_emb(motif_id)              # (B, motif_dim)
        nfeat = self.pos_emb(n.clamp(max=self.n_max))  # (B, 8)
        node_in = torch.cat([x, motif[:, None, :].expand(B, N, -1),
                             nfeat[:, None, :].expand(B, N, -1)], dim=-1)
        h = self.norm(self.coord_in(node_in.reshape(-1, 3 + self.motif_dim + 8)))
        h = h.reshape(B, N, self.hidden)
        for _ in range(self.n_layers):
            src, dst, ef = kNN_graph(x)                 # each (B,N,k)
            k = src.shape[2]
            h_exp = h.unsqueeze(2).expand(B, N, k, self.hidden)
            h_src = h_exp.gather(1, src.unsqueeze(-1).expand(B, N, k, self.hidden))
            h_dst = h_exp.gather(1, dst.unsqueeze(-1).expand(B, N, k, self.hidden))
            msg = self.msg(torch.cat([h_src, h_dst, self.ef_proj(ef)], dim=-1))   # (B,N,k,H)
            msg_flat = msg.reshape(B, -1, self.hidden)
            dst_flat = dst.reshape(B, -1)
            agg = torch.zeros_like(h)
            for b in range(B):                            # small-batch loop
                agg[b].index_add_(0, dst_flat[b], msg_flat[b])
            h = self.norm(self.upd(torch.cat([h, agg], dim=-1)))
        dx = self.out(h)
        return x + dx * 0.1                            # small learned step

    def _center(self, x):
        c = x.mean(dim=1, keepdim=True)
        return x - c


def load_dataset():
    with open(DATASET, "r", encoding="utf-8") as fh:
        return json.load(fh)


def augment(sample, rng, n_aug=20, sigma=0.08):
    """Rotations + perturbations of one structure -> list of (coords, E, motif)."""
    coords = np.array(sample["coords"], dtype=np.float64)
    out = []
    for _ in range(n_aug):
        Q = random_rotation(rng)
        c = coords @ Q.T
        c = c + rng.normal(0, sigma, c.shape)
        out.append((c, np_lj_energy(c), sample["motif"]))
    return out


def random_rotation(rng):
    """Uniform random rotation matrix (QR of Gaussian)."""
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))
    return Q


def train_model(model, records, motif_of_n, epochs=60, lr=5e-4, lam_reg=0.05,
                aug_per_sample=20, sigma=0.08, seed=0, verbose=True,
                grad_clip=1.0):
    """Energy-weighted training (path 2): loss = E_LJ(pred) + lam*||pred-target||^2.

    Gradient clipping keeps the energy-term gradients (which explode when the
    model proposes overlapping atoms) from destabilising Adam.
    """
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    hist = []
    for epoch in range(epochs):
        items = []
        for key, sample in records.items():
            items.extend(augment(sample, rng, n_aug=aug_per_sample, sigma=sigma))
        rng.shuffle(items)
        # group by N for batch construction
        by_n = {}
        for it in items:
            by_n.setdefault(it[0].shape[0], []).append(it)
        tot_loss = 0.0
        nb = 0
        for n, group in by_n.items():
            for i in range(0, len(group), 8):
                chunk = group[i:i + 8]
                B = len(chunk)
                xs = torch.stack([torch.tensor(c, dtype=torch.float32) for c, _, _ in chunk])
                ns = torch.tensor([n] * B, dtype=torch.long)
                ms = torch.tensor([MOTIFS.index(m) for _, _, m in chunk], dtype=torch.long)
                targets = torch.stack([torch.tensor(c, dtype=torch.float32) for c, _, _ in chunk])
                xs_noisy = xs + torch.tensor(rng.normal(0, sigma, xs.shape), dtype=torch.float32)
                pred = model(xs_noisy, ns, ms)
                E = torch_lj_energy(pred)
                reg = ((pred - targets) ** 2).mean()
                loss = E.mean() + lam_reg * reg
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
                tot_loss += float(loss.detach())
                nb += 1
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"epoch {epoch:3d}  loss {tot_loss / max(nb,1):.4f}")
            hist.append((epoch, tot_loss / max(nb, 1)))
    return hist


if __name__ == "__main__":
    ds = load_dataset()
    print(f"dataset: {len(ds)} structures")
    model = MPNNSeed()
    print(model)
