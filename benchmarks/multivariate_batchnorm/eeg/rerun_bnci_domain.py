"""
Final runs of tune_bnci_domain.py again, with the selected settings of each arm except for the given ones (no new
tuning), e.g. a larger momentum of the running statistics, which lag behind the weights in evaluation
(M. Gallet, revue technique BN, 2026: momentum 0.3 to 0.5). SQRTS is run for each theta of --thetas.

With --reestimate, the runs are also evaluated with the running statistics recomputed after training.

Usage: python rerun_bnci_domain.py [--momentum 0.5] [--reestimate] [--bns SQRTS SQRT scalar] [--thetas 1.0 0.8]
       [--jobs 2]
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np

from train_bnci_domain import run
from tune_bnci_domain import BNS, FINAL_SEEDS, RESULTS, needed, path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="bnci2014_001.npz")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--bns", nargs="*", default=BNS)
    parser.add_argument("--momentum", type=float)
    parser.add_argument("--reestimate", action="store_true")
    parser.add_argument("--thetas", nargs="*", type=float, default=[1.0])
    args = parser.parse_args()
    _, selected = needed(args.bns)
    npz = np.load(args.data)
    data = (npz["covariances"], npz["labels"], npz["subjects"])
    jobs = []
    for bn in args.bns:
        hp = dict(selected[bn])
        if args.momentum is not None:
            hp["momentum"] = args.momentum
        if args.reestimate:
            hp["reestimate"] = True
        thetas = args.thetas if bn == "SQRTS" else [hp["theta"]]
        arm = f"dom_{bn}_domain"
        jobs += [
            (data, arm, s, hp | {"theta": t}, path(arm, hp | {"theta": t}, s))
            for t in thetas
            for s in FINAL_SEEDS
        ]
    jobs = [j for j in jobs if not os.path.exists(j[-1])]
    print(f"{len(jobs)} runs", flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    with Pool(args.jobs) as pool:
        for p in pool.imap_unordered(run, jobs):
            print(p, flush=True)
