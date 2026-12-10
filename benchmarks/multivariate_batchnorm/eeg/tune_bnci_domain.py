"""
Tuning and final runs of train_bnci_domain.py, for the arms with one batch norm per subject and a bias per subject
("dom_<bn>_domain"), and with --shared the same settings with a shared bias ("dom_<bn>_shared").
Batch size 32 and momentum 0.1 (HP). Selection by the mean validation accuracy over the tuning seeds, on splits other
than those of the final seeds:
- stage 1: learning rate, alpha at its default;
- stage 2: alpha (ADA0, ADA, SQRT and SQRTS only), at the best learning rate;
- stage 3: theta (SQRTS only), at the best learning rate and alpha;
- final: the selected settings on the final seeds (the test trials of train_bnci.py).
A choice on the edge of its grid adds the next value (x3, not for theta) and the stage runs again.
Results in results/bnci_tuned/<arm>_lr<lr>_b<batch>_m<momentum>_a<alpha>[_t<theta>]_seed<seed>.json.

Usage: python tune_bnci_domain.py --data bnci2014_001.npz [--jobs 2] [--bns meanonly scalar ...] [--shared]
       [--arms pool_none pool_brooks ...]
"""

import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np

from train_bnci_domain import ADAPTIVE, HP, run


RESULTS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "results", "bnci_tuned"
)
TUNING_SEEDS = (100, 101)
FINAL_SEEDS = tuple(range(10))
BNS = ("meanonly", "scalar", "LW", "ADA", "SQRT", "SQRTS", "FIXB", "DIAG")
# existing Riemannian BNs, tuned as the arms of BNS: no BN, Brooks et al. 2019 with one BN, then one BN per subject
# with a shared bias, Kobler et al. 2022 with one BN, then one BN per subject with a shared bias (SPDDSMBN)
BASELINES = (
    "pool_none",
    "pool_brooks",
    "dom_brooks_shared",
    "pool_kobler",
    "dom_kobler_shared",
)
# grid, and bounds of the extensions, of each hyperparameter
GRIDS = {
    "lr": ((3e-3, 1e-2, 3e-2), (1e-4, 0.3)),
    "alpha": ((0.03, 0.1, 0.3), (0.01, 0.9)),
    "theta": ((0.2, 0.4, 0.6, 0.8, 0.9, 1.0), (0.2, 1.0)),
}
STAGES = (("lr",), ("alpha",), ("theta",))


def path(arm, hp, seed):
    name = f"{arm}_lr{hp['lr']:g}_b{hp['batch']}_m{hp['momentum']:g}_a{hp['alpha']:g}"
    if arm.split("_")[1] == "SQRTS":
        name += f"_t{hp['theta']:g}"
    if hp.get("reestimate"):
        name += "_re"
    return os.path.join(RESULTS, f"{name}_seed{seed}.json")


def val(arm, hp):
    """mean validation accuracy over the tuning seeds, None if a run is missing (-1 if it failed)"""
    accs = []
    for seed in TUNING_SEEDS:
        if not os.path.exists(path(arm, hp, seed)):
            return None
        with open(path(arm, hp, seed)) as f:
            accs.append(json.load(f).get("val", -1.0))
    return float(np.mean(accs))


def grid(arm, key):
    """values of key: the grid, and the extensions found in the results"""
    values = set(GRIDS[key][0])
    for p in glob.glob(os.path.join(RESULTS, f"{arm}_*.json")):
        with open(p) as f:
            values.add(json.load(f)["hp"][key])
    return sorted(values)


def extend(values, best, key):
    """the next value beyond best if best is on the edge of values, else None"""
    low, high = GRIDS[key][1]
    if best == values[0] and best / 3 >= low:
        return best / 3
    if best == values[-1] and best * 3 <= high:
        return best * 3
    return None


def select(arm):
    """(jobs still needed to select the settings of arm, selected settings or None)"""
    bn = arm.split("_")[1]
    hp = dict(HP)
    for keys in STAGES:
        keys = [
            k
            for k in keys
            if (k != "alpha" or bn in ADAPTIVE) and (k != "theta" or bn == "SQRTS")
        ]
        if not keys:
            continue
        values = {k: grid(arm, k) for k in keys}
        cells = [dict(hp)]
        for k in keys:
            cells = [c | {k: v} for c in cells for v in values[k]]
        scores = [val(arm, c) for c in cells]
        missing = [c for c, s in zip(cells, scores) if s is None]
        if missing:
            return [(arm, c, s) for c in missing for s in TUNING_SEEDS], None
        hp = cells[int(np.argmax(scores))]
        new = {k: extend(values[k], hp[k], k) for k in keys}
        new = {k: v for k, v in new.items() if v is not None}
        if new:
            return [
                (arm, hp | {k: v}, s) for k, v in new.items() for s in TUNING_SEEDS
            ], None
    return [], hp


def needed(bns, shared=False, arms=()):
    """jobs of the current step: tuning of the per-subject bias of bns and of the other arms, then final runs (of
    both biases of bns if shared). Settings selected by bn, and by arm for the other arms"""
    jobs, selected = [], {}
    for key in list(bns) + list(arms):
        tuning, hp = select(key if key in arms else f"dom_{key}_domain")
        jobs += tuning
        selected[key] = hp
    if not jobs:
        for key, hp in selected.items():
            arm = key if key in arms else f"dom_{key}_domain"
            jobs += [(arm, hp, s) for s in FINAL_SEEDS]
    if shared and not [j for j in jobs if not os.path.exists(path(*j))]:
        for bn in bns:
            jobs += [(f"dom_{bn}_shared", selected[bn], s) for s in FINAL_SEEDS]
    return [j for j in jobs if not os.path.exists(path(*j))], selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="bnci2014_001.npz")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--bns", nargs="*", default=BNS)
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--arms", nargs="*", default=[], help="e.g. the BASELINES")
    args = parser.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    npz = np.load(args.data)
    data = (npz["covariances"], npz["labels"], npz["subjects"])
    with Pool(args.jobs) as pool:
        while True:
            jobs, selected = needed(args.bns, args.shared, args.arms)
            if not jobs:
                break
            # slowest first: the GAH mean, then the full modes
            jobs.sort(key=lambda j: j[0].split("_")[1] != "meanonly")
            print(f"{len(jobs)} runs", flush=True)
            for p in pool.imap_unordered(
                run, [(data, arm, s, hp, path(arm, hp, s)) for arm, hp, s in jobs]
            ):
                print(p, flush=True)
    print(json.dumps(selected, indent=1))
