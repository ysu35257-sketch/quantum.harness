"""Smoke test: 2-epoch train + one full pipeline on N=38 (speed + sanity)."""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnnp_model import MPNNSeed, load_dataset, train_model
from gnn_campaign import MOTIF_OF_N, full_pipeline

records = load_dataset()
model = MPNNSeed()
t0 = time.time()
train_model(model, records, MOTIF_OF_N, epochs=2, seed=0, verbose=True)
print(f"2-epoch train: {time.time()-t0:.1f}s")
rng = np.random.default_rng(42)
t0 = time.time()
r = full_pipeline(model, 38, "fcc", 1, rng)
print(f"pipeline N=38: {time.time()-t0:.1f}s  gen_E={r['gen_E']:.3f} final={r['final_E']:.3f}")
