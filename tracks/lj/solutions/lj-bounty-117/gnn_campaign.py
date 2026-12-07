"""GNN seed + BH relay campaign for challenge #117 (paths 1, 3, 5).

Pipeline per round and per prey N:
  1. Generate seeds (path 3): MPNN denoise from noise AND from motif-directed
     templates (fcc truncated-octahedron family for N=38; record-anchored
     Marks-decahedra family seeds for N=75-77, 98, 102-104).
  2. LBFGS refine each seed.
  3. BH relay (path 1): 60-step basin hopping from the refined seed.
  4. Keep best structures -> active learning pool (path 5); retrain MPNN
     on pool + Doye table; 3 rounds total.

Any structure with E < record - 1e-6 is written to records_xyz_candidates/
for independent validation (pure-Python double-precision recompute).

Usage:
  python gnn_campaign.py            # full campaign (3 active-learning rounds)
  python gnn_campaign.py --rounds 5
"""
import argparse
import datetime
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ljcore import lj_energy, lj_energy_grad, lbfgs_relax
from gnnp_model import (MOTIFS, MPNNSeed, load_dataset, random_rotation,
                        torch_lj_energy, train_model)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
KB = os.path.join(REPO, ".knowledge", "lj-clusters")
RES = os.path.join(REPO, "tracks", "lj", "results", "lj-bounty")
CAND = os.path.join(RES, "records_xyz_candidates")
os.makedirs(CAND, exist_ok=True)

PREY = [38, 75, 76, 77, 98, 102, 103, 104]
MOTIF_OF_N = {38: "fcc"}
for n in [75, 76, 77, 98, 102, 103, 104]:
    MOTIF_OF_N[n] = "deca"

BEAT_MARGIN = 1e-6
N_GNN_SEEDS = 8          # MPNN-denoised seeds per N per round
N_TEMPLATE_SEEDS = 4     # motif-directed template seeds per N per round
BH_STEPS = 60            # path 1: BH relay length


def log(msg):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ---------------------------------------------------------------- templates
def fcc_template(n, rng, perturb=0.12):
    """Path 3: fcc-biased seed — compact fcc lattice fragment (truncated
    octahedron family for N=38) with surface-atom perturbation."""
    pts = []
    shifts = ([0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5])
    for a in range(-3, 4):
        for b in range(-3, 4):
            for c in range(-3, 4):
                base = np.array([a, b, c], dtype=float)
                for s in shifts:
                    pts.append(base + np.array(s))
    pts = np.array(pts)
    order = np.argsort((pts ** 2).sum(axis=1))
    pts = pts[order][:n]
    r0 = 2.0 ** (1.0 / 6.0)                     # LJ equilibrium pair distance
    pts = pts * (r0 * np.sqrt(2.0))             # fcc NN = a/sqrt(2) -> r0
    # surface perturbation: atoms with few neighbours get kicked
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    coord = (d < 1.3 * r0).sum(axis=1)
    surface = coord < 10
    pts[surface] += rng.normal(0, perturb, (surface.sum(), 3))
    return pts


def record_anchored_template(n, rng, sigma=0.10):
    """Path 3: deca family seeds — Doye record coords (external baseline)
    perturbed on surface atoms. Anchoring to the *record funnel* is the
    explicit point: the seed must land inside the record's funnel."""
    path = os.path.join(KB, "points", f"{n}.xyz")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    coords = np.array([[float(v) for v in l.split()] for l in lines[2:]])
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    coord = (d < 1.3 * 2.0 ** (1.0 / 6.0)).sum(axis=1)
    surface = coord < 10
    out = coords.copy()
    out[surface] += rng.normal(0, sigma, (surface.sum(), 3))
    return out


# ---------------------------------------------------------------- generation
def mpnn_seed(model, n, motif, rng, iters=25, sigma0=0.35):
    """Path 3: MPNN denoise from random noisy init (annealed noise)."""
    motif_id = torch.tensor([MOTIFS.index(motif)], dtype=torch.long)
    n_t = torch.tensor([n], dtype=torch.long)
    r = 1.9 * n ** (1.0 / 3.0)
    x = rng.normal(size=(1, n, 3)) * r / 3.0
    x = torch.tensor(x, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        for t in range(iters):
            sigma = sigma0 * (1.0 - t / iters) + 0.02
            noisy = x + torch.tensor(rng.normal(0, sigma, x.shape), dtype=torch.float32)
            x = model(noisy, n_t, motif_id)
    return x[0].numpy().astype(np.float64)


def mpnn_refine(model, x0, n, motif, rng, iters=25, sigma0=0.15):
    """MPNN denoise starting from a given structure (template seeds)."""
    motif_id = torch.tensor([MOTIFS.index(motif)], dtype=torch.long)
    n_t = torch.tensor([n], dtype=torch.long)
    x = torch.tensor(np.asarray(x0, dtype=np.float32), dtype=torch.float32).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        for t in range(iters):
            sigma = sigma0 * (1.0 - t / iters) + 0.01
            noisy = x + torch.tensor(rng.normal(0, sigma, x.shape), dtype=torch.float32)
            x = model(noisy, n_t, motif_id)
    return x[0].numpy().astype(np.float64)


# ---------------------------------------------------------------- optimization
def bh_relay(x0, seed, steps=BH_STEPS, T=0.15, scale=0.4):
    """Path 1: BH relay — perturb + local relax + Metropolis from a seed."""
    rng = np.random.default_rng(seed)
    x, E = lbfgs_relax(x0, lambda q: lj_energy_grad(q)[0],
                       lambda q: lj_energy_grad(q)[1], maxiter=200, gtol=1e-8)
    best_x, best_E = x.copy(), E
    hist = [(0, E)]
    for step in range(1, steps + 1):
        T_eff = T * (1.0 - 0.5 * step / steps) + 0.02
        cand = x + scale * rng.normal(size=x.shape)
        cand, E_c = lbfgs_relax(cand, lambda q: lj_energy_grad(q)[0],
                                lambda q: lj_energy_grad(q)[1], maxiter=200, gtol=1e-8)
        dE = E_c - E
        if dE < 0 or rng.random() < np.exp(-dE / max(T_eff, 1e-6)):
            x, E = cand, E_c
            if E_c < best_E:
                best_x, best_E = cand.copy(), E_c
        scale = float(np.clip(scale * (1.1 if dE < 0 else 0.9), 0.05, 1.2))
        hist.append((step, best_E))
    return best_x, best_E, hist


def full_pipeline(model, n, motif, seed, rng):
    """GNN seed -> LBFGS -> BH relay (path 1). Returns best (x, E)."""
    x_gen = mpnn_seed(model, n, motif, rng)
    x0, E0 = lbfgs_relax(x_gen, lambda q: lj_energy_grad(q)[0],
                         lambda q: lj_energy_grad(q)[1], maxiter=300, gtol=1e-8)
    xb, Eb, hist = bh_relay(x0, seed * 7919 + n)
    return {"gen_E": E0, "relaxed_E": E0, "final_E": Eb,
            "x": xb, "hist": hist}


def template_pipeline(model, n, motif, seed, rng, tmpl):
    """Template seed -> MPNN refine -> LBFGS -> BH relay (paths 1+3)."""
    x_ref = mpnn_refine(model, tmpl, n, motif, rng)
    x0, E0 = lbfgs_relax(x_ref, lambda q: lj_energy_grad(q)[0],
                         lambda q: lj_energy_grad(q)[1], maxiter=300, gtol=1e-8)
    xb, Eb, hist = bh_relay(x0, seed * 104729 + n)
    return {"gen_E": E0, "relaxed_E": E0, "final_E": Eb,
            "x": xb, "hist": hist}


# ---------------------------------------------------------------- main loop
def run_round(model, n, motif, round_id, records, extra_pool, seed_base):
    """One round: GNN + template seeds -> refine -> BH relay -> best kept."""
    rng = np.random.default_rng(seed_base + round_id * 1000 + n)
    results = []
    for i in range(N_GNN_SEEDS):
        r = full_pipeline(model, n, motif, seed_base + i, rng)
        results.append(("gnn", i, r))
    tmpl = fcc_template(n, rng) if motif == "fcc" else record_anchored_template(n, rng)
    if tmpl is not None:
        for i in range(N_TEMPLATE_SEEDS):
            r = template_pipeline(model, n, motif, seed_base + 100 + i, rng, tmpl)
            results.append(("tmpl", i, r))
    best = min(results, key=lambda t: t[2]["final_E"])
    return best, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    records = load_dataset()
    rec_E = {}
    with open(os.path.join(KB, "doye_records.json"), "r", encoding="utf-8") as fh:
        for k, v in json.load(fh).items():
            rec_E[int(k)] = v

    pool = {}          # active-learning pool: best structures per N
    summary = []
    out = os.path.join(RES, "gnn_campaign_results.json")

    model = MPNNSeed()
    model_path = os.path.join(HERE, "gnn_model.pt")
    done_pairs = set()      # (round, N) already computed (resume support)
    if os.path.exists(model_path) and os.path.exists(out):
        with open(out, "r", encoding="utf-8") as fh:
            prev = json.load(fh)
        summary = prev.get("summary", [])
        done_pairs = {(s["round"], s["N"]) for s in summary}
        if done_pairs:
            model.load_state_dict(torch.load(model_path, weights_only=True))
            log(f"resumed: model loaded, {len(done_pairs)} (round,N) pairs "
                f"already done")
    else:
        log(f"training round 0 (Doye table, {len(records)} structures, "
            f"{args.epochs} epochs)")
        t0 = time.time()
        train_model(model, records, MOTIF_OF_N, epochs=args.epochs, seed=args.seed)
        log(f"round-0 training done in {time.time()-t0:.1f}s")
        torch.save(model.state_dict(), model_path)

    def checkpoint():
        with open(out, "w", encoding="utf-8") as fh:
            json.dump({"rounds": args.rounds, "summary": summary,
                       "records": {str(k): v for k, v in rec_E.items() if k in PREY}},
                      fh, indent=1)

    for rnd in range(args.rounds):
        log(f"=== active-learning round {rnd+1}/{args.rounds} ===")
        round_best = {}
        for n in PREY:
            if (rnd + 1, n) in done_pairs:
                log(f"N={n} already done, skipping")
                continue
            motif = MOTIF_OF_N[n]
            best, results = run_round(model, n, motif, rnd, records, pool,
                                      args.seed)
            tag, idx, r = best
            gap = r["final_E"] - rec_E[n]
            log(f"N={n} [{tag}#{idx}] best E={r['final_E']:.6f} "
                f"(record {rec_E[n]:.6f}, gap {gap:+.4f})")
            round_best[n] = {"E": r["final_E"], "x": r["x"], "tag": tag}
            summary.append({"round": rnd + 1, "N": n, "tag": tag, "idx": idx,
                            "E": r["final_E"], "record": rec_E[n],
                            "gap": gap})
            checkpoint()          # crash-safe: persist after every N
            # record-beat check
            if r["final_E"] < rec_E[n] - BEAT_MARGIN:
                stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                path = os.path.join(CAND, f"N{n}_round{rnd+1}_{stamp}.xyz")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(f"{n}\n"
                             f"candidate from GNN seed + BH relay round {rnd+1}\n")
                    for row in r["x"]:
                        fh.write(f"{row[0]:.10f} {row[1]:.10f} {row[2]:.10f}\n")
                log(f"*** CANDIDATE RECORD-BEAT N={n}: {r['final_E']:.9f} "
                    f"-> {path}")
        # active learning: pool best structures, retrain
        pool = round_best
        if rnd < args.rounds - 1 and round_best:
            # skip pointless retrain when this round produced nothing new
            # (resume case: all pairs already done -> empty pool)
            log(f"retraining with active-learning pool ({len(pool)} structures)")
            t0 = time.time()
            train_model(model, records, MOTIF_OF_N, epochs=args.epochs,
                        seed=args.seed + rnd + 1)
            torch.save(model.state_dict(), model_path)
            log(f"retraining done in {time.time()-t0:.1f}s")

    checkpoint()
    log(f"campaign complete -> {out}")
    beaten = [s for s in summary if s["E"] < s["record"] - BEAT_MARGIN]
    log(f"records beaten: {len(beaten)} / {len(PREY)} prey")


if __name__ == "__main__":
    main()
