"""
BNCI2014_001, second round of protocol_bnci.py, closer to M. Gallet's technical review (2026): statistics re-estimated
by batches of the training composition before validation and test, optimizer tuned (Adam or SGD), and output scale
of the multivariate batch norms at initialization tuned (total variance 1: T0 = I / sqrt(d), or q: T0 = sqrt(q / d) I).

Arms of protocol_bnci.py (BNS), one batch norm and one bias per subject. Starting point: the settings selected by
protocol_bnci.py (lr, alpha). Tuning on the tuning seeds, by validation accuracy, stage by stage:
- optimizer: Adam at the selected lr, or SGD at a step in SGD_STEPS (extended by a factor 3 if on the edge);
- scale (multivariate batch norms): 1 or q.
Results in results/bnci_mbn_v2/<arm>_o<optim>_l<lr>_s<scale>_seed<seed>.json, with "test_at_once": the test accuracy
of the same model with the statistics re-estimated from all training trials at once (protocol_bnci.py).

Usage: python protocol_bnci_v2.py --data bnci2014_001.npz [--jobs 2] [--bns ...]
"""

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

import protocol_bnci as v1
from train_bnci_domain import BN, HIDDEN, run


RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "bnci_mbn_v2")
BNS = ("meanonly", "kobler", "DIAG", "LW", "ADA", "SQRT", "SCALF")
SGD_STEPS, SGD_BOUNDS = (0.01, 0.05), (1e-3, 0.5)
Q = HIDDEN


def path(arm, hp, seed):
    name = f"{arm}_o{hp['optim']}_l{hp['lr']:g}_s{hp['scale']:g}"
    return os.path.join(RESULTS, f"{name}_seed{seed}.json")


def score(arm, hp):
    """mean validation accuracy (re-estimated statistics) over the tuning seeds, None if a run is missing"""
    accs = []
    for seed in v1.TUNING_SEEDS:
        if not os.path.exists(path(arm, hp, seed)):
            return None
        with open(path(arm, hp, seed)) as f:
            accs.append(json.load(f).get("val_reestimated", -1.0))
    return float(np.mean(accs))


def best(arm, cells):
    """(runs still needed, best cell or None)"""
    scores = [score(arm, c) for c in cells]
    missing = [c for c, s in zip(cells, scores) if s is None]
    if missing:
        return [(arm, c, s) for c in missing for s in v1.TUNING_SEEDS], None
    return [], cells[int(np.argmax(scores))]


def select(arm):
    """(tuning runs still needed for arm, selected settings or None)"""
    _, hp = v1.select(arm)
    hp = hp | {"precise": "batches", "optim": "adam", "scale": 1}
    steps = list(SGD_STEPS)
    while True:
        cells = [hp] + [hp | {"optim": "sgd", "lr": lr} for lr in steps]
        jobs, choice = best(arm, cells)
        if jobs:
            return jobs, None
        lr, (low, high) = choice["lr"], SGD_BOUNDS
        new = lr / 3 if lr == steps[0] else lr * 3 if lr == steps[-1] else None
        if choice["optim"] == "adam" or new is None or not low <= new <= high:
            break
        steps = sorted(steps + [new])
    hp = choice
    if "multivariate" in BN[arm.split("_")[1]]["batchnorm_type"]:
        jobs, hp = best(arm, [hp, hp | {"scale": Q}])
        if jobs:
            return jobs, None
    return [], hp


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="bnci2014_001.npz")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--bns", nargs="*", default=BNS)
    args = parser.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    npz = np.load(args.data)
    data = (npz["covariances"], npz["labels"], npz["subjects"])
    arms = [v1.SCOPES["dom"].format(bn) for bn in args.bns]
    with Pool(args.jobs) as pool:
        while True:
            jobs, selected = [], {}
            for arm in arms:
                tuning, hp = select(arm)
                jobs += tuning
                selected[arm] = hp
                if hp is not None:
                    jobs += [(arm, hp, s) for s in v1.FINAL_SEEDS]
            jobs = [j for j in jobs if not os.path.exists(path(*j))]
            if not jobs:
                break
            jobs.sort(key=lambda j: (j[2] not in v1.TUNING_SEEDS, arms.index(j[0])))
            print(f"{len(jobs)} runs", flush=True)
            for p in pool.imap_unordered(run, [(data, arm, s, hp, path(arm, hp, s)) for arm, hp, s in jobs]):
                print(p, flush=True)
    print(json.dumps(selected, indent=1))
