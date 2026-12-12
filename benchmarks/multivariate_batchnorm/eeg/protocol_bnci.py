"""
BNCI2014_001, protocol in the spirit of M. Gallet's technical review of the multivariate batch norm (2026): every
arm gets its own settings, and the model is evaluated with "precise" statistics, recomputed from all its training
trials. With Adam, the frame of the BiMap output turns during training (the batch norm makes the loss nearly
invariant to these rotations), so the running statistics average batches seen in different frames and the model
evaluated with them is close to chance early in training. The running-statistics results are still reported.

Arms (train_bnci_domain.py): one SPDnet for all subjects, the batch norm in two scopes, "pool_<bn>" (one batch norm,
batches mixing subjects) and "dom_<bn>_domain" (one batch norm and one bias per subject, batches of one subject), for
<bn> in BNS: centring only (GAH mean), Kobler's scalar variance, the diagonal tensor, and the full tensors LW, ADA,
SQRT, ADAS (ADA with the shrinkage theta toward the scalar normalization) and SCALF (scalar normalization with the full
bias: ADA with shrinkage 1).

Training (HP of train_bnci_domain.py, with "select": "loss", "precise": True): Adam, batches of 32 trials, the
learning rate halved after 10 epochs without a lower validation loss, training stopped after 20, at most 200 epochs,
the model of the lowest validation loss, all with the precise statistics.
Tuning, on the tuning seeds (splits other than those of the final seeds), stage by stage:
- the learning rate;
- the batch weight alpha (ADA, SQRT, ADAS, SCALF);
- the shrinkage theta (ADAS).
A choice on the edge of its grid adds the next value (bounds in GRIDS) and the stage runs again.
Results in results/bnci_mbn/<arm>_lr<lr>[_a<alpha>][_t<theta>]_seed<seed>.json.

Usage: python protocol_bnci.py --data bnci2014_001.npz [--jobs 2] [--scopes dom pool] [--bns ADA SQRT ...]
       [--hidden 8 --results bnci_mbn_q8]
"""

import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np

from train_bnci_domain import ADAPTIVE, HP, SHRUNK, run


RESULTS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "results", "bnci_mbn"
)
BNS = ("meanonly", "kobler", "DIAG", "LW", "ADA", "SQRT", "ADAS", "SCALF")
SCOPES = {"dom": "dom_{}_domain", "pool": "pool_{}"}
PROTOCOL = HP | {"select": "loss", "precise": True, "patience": 20}
TUNING_SEEDS = (100, 101)
FINAL_SEEDS = tuple(range(5))
# grid, and bounds of the extensions (factor 3, or the bounds themselves for theta)
GRIDS = {
    "lr": ((1e-3, 3e-3, 1e-2), (1e-4, 0.3)),
    "alpha": ((0.03, 0.1, 0.3), (0.01, 0.9)),
    "theta": ((0.25, 0.5, 0.75), (0.1, 0.9)),
}
STAGES = ("lr", "alpha", "theta")


def keys(arm):
    """the hyperparameters tuned for arm"""
    bn = arm.split("_")[1]
    return [
        k
        for k in STAGES
        if k == "lr" or (k == "alpha" and bn in ADAPTIVE) or (k == "theta" and bn in SHRUNK)
    ]


def path(arm, hp, seed):
    name = arm + "".join(
        f"_{k[0]}{hp[k]:g}" for k in ("lr", "alpha", "theta") if k in keys(arm)
    )
    return os.path.join(RESULTS, f"{name}_seed{seed}.json")


def score(arm, hp):
    """mean validation accuracy (precise statistics) over the tuning seeds, None if a run is missing (-1 if failed)"""
    accs = []
    for seed in TUNING_SEEDS:
        if not os.path.exists(path(arm, hp, seed)):
            return None
        with open(path(arm, hp, seed)) as f:
            accs.append(json.load(f).get("val_reestimated", -1.0))
    return float(np.mean(accs))


def grid(arm, key):
    """values of key: the grid, and the extensions found in the results of arm"""
    values = set(GRIDS[key][0])
    for p in glob.glob(os.path.join(RESULTS, f"{arm}_*.json")):
        with open(p) as f:
            values.add(json.load(f)["hp"][key])
    return sorted(values)


def extend(values, best, key):
    """the next value beyond best if best is on the edge of values, else None"""
    low, high = GRIDS[key][1]
    if key == "theta":
        step = {values[0]: low, values[-1]: high}.get(best)
        return step if step is not None and step not in values else None
    if best == values[0] and best / 3 >= low:
        return best / 3
    if best == values[-1] and best * 3 <= high:
        return best * 3
    return None


def select(arm):
    """(tuning runs still needed for arm, selected settings or None)"""
    hp = dict(PROTOCOL)
    for key in keys(arm):
        cells = [hp | {key: v} for v in grid(arm, key)]
        scores = [score(arm, c) for c in cells]
        missing = [c for c, s in zip(cells, scores) if s is None]
        if missing:
            return [(arm, c, s) for c in missing for s in TUNING_SEEDS], None
        hp = cells[int(np.argmax(scores))]
        new = extend(grid(arm, key), hp[key], key)
        if new is not None:
            return [(arm, hp | {key: new}, s) for s in TUNING_SEEDS], None
    return [], hp


def needed(arms):
    """runs of the current step: tuning runs, and final runs of the arms already tuned"""
    jobs, selected = [], {}
    for arm in arms:
        tuning, hp = select(arm)
        jobs += tuning
        selected[arm] = hp
        if hp is not None:
            jobs += [(arm, hp, s) for s in FINAL_SEEDS]
    return [j for j in jobs if not os.path.exists(path(*j))], selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="bnci2014_001.npz")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--scopes", nargs="*", default=list(SCOPES))
    parser.add_argument("--bns", nargs="*", default=BNS)
    parser.add_argument("--hidden", type=int, help="size of the BiMap output, default HIDDEN")
    parser.add_argument("--results", default="bnci_mbn", help="directory of the results, in results/")
    args = parser.parse_args()
    RESULTS = os.path.join(os.path.dirname(RESULTS), args.results)
    if args.hidden:
        PROTOCOL["hidden"] = args.hidden
    os.makedirs(RESULTS, exist_ok=True)
    npz = np.load(args.data)
    data = (npz["covariances"], npz["labels"], npz["subjects"])
    arms = [SCOPES[scope].format(bn) for scope in args.scopes for bn in args.bns]
    with Pool(args.jobs) as pool:
        while True:
            jobs, selected = needed(arms)
            if not jobs:
                break
            # tuning first, in the order of arms
            jobs.sort(key=lambda j: (j[2] not in TUNING_SEEDS, arms.index(j[0])))
            print(f"{len(jobs)} runs", flush=True)
            for p in pool.imap_unordered(
                run, [(data, arm, s, hp, path(arm, hp, s)) for arm, hp, s in jobs]
            ):
                print(p, flush=True)
    print(json.dumps(selected, indent=1))
