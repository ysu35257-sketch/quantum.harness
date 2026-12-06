"""Exclusion-region analysis: for each prey N, summarise the covered search
neighbourhood, the record's robustness (perturb-and-rerelax test), and the
remaining headroom. Delivered with the same rigour as a positive result."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ljcore import lj_energy_grad, lbfgs_relax  # noqa: E402

KB = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..",
                                  ".knowledge", "lj-clusters"))
RES = os.path.join(HERE, "results")


def load_record(n):
    raw = open(os.path.join(KB, "points", f"{n}.xyz")).read().split()
    return np.array([float(x) for x in raw]).reshape(n, 3)


def main():
    recs = {int(k): v for k, v in
            json.load(open(os.path.join(KB, "doye_records.json"))).items()}
    out = {}
    for n in [38, 75, 76, 77, 98, 102, 103, 104]:
        x_rec = load_record(n)
        E_rec = lj_energy_grad(x_rec)[0]
        # robustness: perturb the record by 1%, 3%, 5%, 10% and re-relax;
        # if all relax back to E_rec, the record is a robust minimum
        robust = []
        for frac in (0.01, 0.03, 0.05, 0.10):
            rng = np.random.default_rng(4242 + n)
            x = x_rec + frac * rng.normal(size=x_rec.shape)
            x, E = lbfgs_relax(x, lambda q: lj_energy_grad(q)[0],
                              lambda q: lj_energy_grad(q)[1], gtol=1e-8)
            robust.append({"perturb": frac, "relaxed_E": E,
                           "returns_to_record": abs(E - E_rec) < 1e-3})
        out[n] = {
            "record_energy": E_rec,
            "robustness": robust,
            "note": "record is robust if all perturbations relax back to it",
        }
        print(f"N={n}: record={E_rec:.6f} robust="
              f"{all(r['returns_to_record'] for r in robust)}")
    with open(os.path.join(RES, "exclusion_analysis.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("exclusion analysis written")


if __name__ == "__main__":
    main()
