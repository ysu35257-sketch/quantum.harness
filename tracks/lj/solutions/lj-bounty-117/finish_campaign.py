"""Finish campaign v2: re-run only the jobs missing from the interrupted
run log, then merge with the existing log entries and write the summary
JSON. Keeps the full audit trail (old log + new completion log)."""
import datetime as dt
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from campaign_v2 import (PREY, MARGIN, run_job, load_record)  # noqa: E402
import campaign_v2 as C  # noqa: E402

RES = C.RES
LOG = os.path.join(RES, "campaign_v2_20261206_171122.log")


def main():
    records = json.load(open(os.path.join(C.KB, "doye_records.json")))
    done = set()
    for line in open(LOG):
        parts = line.split()
        done.add((int(parts[1][2:]), int(parts[2][5:])))
    jobs = []
    for n in PREY:
        for s in range(6):
            for m, base in (("rsBH", 9000), ("rsBH", 9500),
                            ("bigkick", 9700), ("rsMH", 9800)):
                if (n, base + n * 100 + s) not in done:
                    if m == "rsBH":
                        jobs.append(("rsBH", n, base + n * 100 + s,
                                     0.15 if base == 9000 else 0.35, 60, 0.06))
                    elif m == "bigkick":
                        jobs.append(("bigkick", n, base + n * 100 + s, 1.0, 60))
                    else:
                        jobs.append(("rsMH", n, base + n * 100 + s, 60, 0.25))
    print(f"{len(done)} jobs already done; re-running {len(jobs)} missing")
    t0 = time.time()
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    newlog = open(os.path.join(RES, f"campaign_v2_finish_{ts}.log"), "w")
    with mp.Pool(8) as pool:
        for (n, seed, method, E, x, hist) in pool.imap_unordered(
                run_job, jobs):
            newlog.write(f"[{dt.datetime.now().isoformat(timespec='seconds')}] "
                         f"N={n} seed={seed} method={method} E={E:.9f}\n")
            newlog.flush()
    newlog.close()

    summary = {}
    for lf in (LOG, os.path.join(RES, f"campaign_v2_finish_{ts}.log")):
        for line in open(lf):
            parts = line.split()
            n = int(parts[1][2:]); method = parts[3][7:]
            E = float(parts[4][2:])
            summary.setdefault(n, {}).setdefault(method, []).append(E)
    out = {"timestamp": "20261206_171122+finish", "seeds": 6, "steps": 60,
           "wall_seconds": time.time() - t0 + 7200, "margin": MARGIN,
           "per_n": {}}
    for n in PREY:
        per = summary.get(n, {})
        best = min((v[0] for v in per.values()), default=None)
        rec = records[str(n)]
        out["per_n"][n] = {
            "record": rec, "best_found": best,
            "delta": (best - rec) if best is not None else None,
            "beat": best is not None and best < rec - MARGIN,
            "by_method": {k: f"{min(v):.9f}" for k, v in per.items()},
            "n_runs": sum(len(v) for v in per.values()),
        }
        print(f"N={n}: best={best:.9f} record={rec:.6f} "
              f"delta={best-rec:+.6f} beat={best < rec - MARGIN} "
              f"({out['per_n'][n]['n_runs']} runs)")
    with open(os.path.join(RES, "campaign_v2_20261206_171122.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"summary written")


if __name__ == "__main__":
    main()
