"""
Runs the synthetic validation of the full variants (see simulate.py) on one of the grids below.
One file per configuration and seed in results/, existing files are skipped.

Usage: python run.py [--grid main] [--jobs 2] [--seeds 10] [--batches 2000]
"""

import argparse
import json
import os
from multiprocessing import Pool

import torch
from simulate import recorded_batches, simulate


RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


ALPHA, BETA = 0.1, 0.01  # defaults of the layer


def grid_main():
    """(geometry, p, K, kappa, shift, alpha, beta): batch sizes in the three rank regimes, the same for d = 21
    with batch-dependent means, then ill-conditioned C* for d = 21, K = 16"""
    Ks = {6: (4, 8, 16, 22, 32, 64), 16: (32, 137, 256)}
    configs = [
        (g, p, K, 100, 0.0) for g in ("AI", "LE", "SKL") for p in Ks for K in Ks[p]
    ]
    configs += [(g, 6, K, 100, 0.05) for g in ("AI", "LE", "SKL") for K in Ks[6]]
    configs += [(g, 6, 16, 10_000, 0.0) for g in ("AI", "LE", "SKL")]
    return [c + (ALPHA, BETA) for c in configs]


def grid_alpha():
    """batch weight alpha of ADA, for d = 21, with fixed or batch-dependent means"""
    return [
        (g, 6, K, 100, shift, alpha, BETA)
        for g in ("AI", "LE", "SKL")
        for K in (4, 16, 64)
        for shift in (0.0, 0.05)
        for alpha in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
    ]


# grid: (configurations, modes, file prefix). The baselines see the batches of the main grid.
GRIDS = {
    "main": (grid_main, ("LW", "ADA", "ADA_run", "SQRT"), ""),
    "baselines": (grid_main, ("DIAG",), "diag_"),
    "alpha": (grid_alpha, ("ADA", "ADA_run"), "alpha_"),
}


def name(geometry, p, K, kappa, shift, alpha, beta, seed):
    return f"{geometry}_p{p}_K{K}_kappa{kappa}_shift{shift}_alpha{alpha}_beta{beta}_seed{seed}.json"


def run(job):
    config, seed, n_batches, modes, prefix = job
    path = os.path.join(RESULTS, prefix + name(*config, seed))
    if not os.path.exists(path):
        torch.set_num_threads(1)
        g, p, K, kappa, shift, alpha, beta = config
        out = simulate(
            g,
            p,
            K,
            kappa,
            shift,
            n_batches=n_batches,
            seed=seed,
            alpha=alpha,
            beta=beta,
            modes=modes,
        )
        out["batches"] = recorded_batches(n_batches)
        with open(path, "w") as f:
            json.dump(out, f)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", choices=GRIDS, default="main")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--batches", type=int, default=2000)
    args = parser.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    # largest runs first
    grid, modes, prefix = GRIDS[args.grid]
    jobs = sorted(
        (
            (c, s, args.batches, modes, prefix)
            for c in grid()
            for s in range(args.seeds)
        ),
        key=lambda job: -job[0][1] * job[0][2],
    )
    with Pool(args.jobs) as pool:
        for path in pool.imap_unordered(run, jobs):
            print(path, flush=True)
