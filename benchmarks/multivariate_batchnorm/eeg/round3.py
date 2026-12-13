"""
Third round, with the settings selected by protocol_bnci.py (no new tuning), one batch norm and one bias per domain:
- session: BNCI, train and validation in the first session, test in the second, with the statistics of the training
  session or re-estimated from the (unlabeled) trials of the test session ("test_adapted");
- regime: synthetic data sets of make_synthetic_domains.py, varying the nuisance nu, the trials per class and domain,
  and the size n of the matrices (BiMap n -> n), for SCALF, ADA and KLIN;
- realign: SQRTR realigned every k steps, on BNCI (q = 16) and on the synthetic data set;
- loso: BNCI, leave one subject out, statistics of the test subject re-estimated from its unlabeled trials.
Results in results/round3/<experiment>/.

Usage: python round3.py [--jobs 2] [--experiments session regime realign]
"""

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

import protocol_bnci as v1
from make_synthetic_domains import make
from train_bnci_domain import run


HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results", "round3")
SESSION_BNS = ("meanonly", "kobler", "DIAG", "LW", "ADA", "SQRTR", "SCALF", "KLIN")
REGIME_BNS = ("SCALF", "ADA", "KLIN")
REGIME_CELLS = [dict(nu=nu) for nu in (0.0, 3.0, 10.0, 30.0)] + [
    dict(n_per_class=15), dict(n_per_class=120), dict(n=6), dict(n=12)
]
REGIME_SEEDS = (0, 1, 2)
REALIGN_EVERY = (10, 100)
LOSO_BNS = ("meanonly", "kobler", "DIAG", "LW", "ADA", "SQRTR", "SCALF")


def selected(arm, results, hidden):
    """settings selected by protocol_bnci.py for arm in results/<results>"""
    v1.RESULTS = os.path.join(os.path.dirname(v1.RESULTS), results)
    v1.PROTOCOL["hidden"] = hidden
    _, hp = v1.select(arm)
    assert hp is not None, f"{arm} not tuned in {results}"
    return hp


def path(experiment, name, seed):
    os.makedirs(os.path.join(RESULTS, experiment), exist_ok=True)
    return os.path.join(RESULTS, experiment, f"{name}_seed{seed}.json")


def session_jobs(bnci):
    data = (bnci["covariances"], bnci["labels"], bnci["subjects"], bnci["sessions"])
    jobs = []
    for bn in SESSION_BNS:
        arm = v1.SCOPES["dom"].format(bn)
        hp = selected(arm, "bnci_mbn", 16) | {"split": "session"}
        jobs += [(data, arm, s, hp, path("session", arm, s)) for s in v1.FINAL_SEEDS]
    return jobs


def regime_jobs():
    jobs = []
    for cell in REGIME_CELLS:
        n = cell.get("n", 8)
        name = "_".join(f"{k}{v:g}" for k, v in cell.items())
        synth = make(**cell)
        data = (synth["covariances"], synth["labels"], synth["subjects"])
        for bn in REGIME_BNS:
            arm = v1.SCOPES["dom"].format(bn)
            # KLIN is not tuned on the synthetic data: the settings of Kobler's batch norm
            hp = selected(arm.replace("KLIN", "kobler"), "synth_mbn", 8) | {"hidden": n}
            jobs += [(data, arm, s, hp, path("regime", f"{name}_{arm}", s)) for s in REGIME_SEEDS]
    return jobs


def realign_jobs(bnci):
    synth = make()
    sets = {
        "bnci": ((bnci["covariances"], bnci["labels"], bnci["subjects"]), "bnci_mbn", 16),
        "synth": ((synth["covariances"], synth["labels"], synth["subjects"]), "synth_mbn", 8),
    }
    jobs = []
    for name, (data, results, hidden) in sets.items():
        arm = v1.SCOPES["dom"].format("SQRTR")
        hp = selected(arm, results, hidden)
        for k in REALIGN_EVERY:
            jobs += [
                (data, arm, s, hp | {"realign_every": k}, path("realign", f"{name}_k{k}", s))
                for s in v1.FINAL_SEEDS
            ]
    return jobs


def loso_jobs(bnci):
    """
    leave one subject out: statistics per subject and shared bias ("dom_<bn>_shared"), or one batch norm ("pool_<bn>"),
    settings of "pool_<bn>" (of "pool_SQRT" for SQRTR); test statistics re-estimated on the test subject or not
    """
    data = (bnci["covariances"], bnci["labels"], bnci["subjects"])
    jobs = []
    for bn in LOSO_BNS:
        hp = selected(f"pool_{bn.replace('SQRTR', 'SQRT')}", "bnci_mbn", 16) | {"split": "subject"}
        for arm in (f"dom_{bn}_shared", f"pool_{bn}"):
            for s in np.unique(bnci["subjects"]):
                jobs.append((data, arm, int(s), hp | {"test_subject": int(s)}, path("loso", f"{arm}_s{s}", 0)))
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="bnci2014_001.npz")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--experiments", nargs="*", default=["session", "regime", "realign"])
    args = parser.parse_args()
    bnci = np.load(args.data)
    builders = {
        "session": lambda: session_jobs(bnci),
        "regime": regime_jobs,
        "realign": lambda: realign_jobs(bnci),
        "loso": lambda: loso_jobs(bnci),
    }
    for experiment in args.experiments:
        jobs = [j for j in builders[experiment]() if not os.path.exists(j[-1])]
        print(f"{experiment}: {len(jobs)} runs", flush=True)
        with Pool(args.jobs) as pool:
            for p in pool.imap_unordered(run, jobs):
                print(p, flush=True)
