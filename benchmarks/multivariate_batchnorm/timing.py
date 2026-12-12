"""
CPU time of the full variants, for K - 1 < d: one training step of the layer (forward and backward, AI,
parallel transport), one inference forward of the layer, and the normalization matrix alone
(eigendecomposition of the d x d training estimate, or rank-K update for SQRT).
The variants of a configuration are timed in turn, call by call, so that a drift of the machine affects them
alike. Median over repetitions, in ms, saved to results/timing.json (or --out).

Usage: python timing.py [--threads 1] [--repeats 40] [--ps 48 64 --ks 32 256 --out timing_large.json]
"""

import argparse
import json
import os
import time

import torch
from run import RESULTS

from yetanotherspdnet.functions.spd_linalg import InvSqrtmSPD
from yetanotherspdnet.nn.batchnorm import (
    BatchNormSPDMeanMultivariateVariance,
    _rank_k_whitening_update,
)
from yetanotherspdnet.random.spd import random_SPD


PS, KS = (6, 16, 22, 32), (16, 32, 64, 256)
MODES = {
    "LW": "ledoit_wolf",
    "ADA": "adaptive",
    "ADA_run": "adaptive_running",
    "SQRT": "sqrt",
}

DTYPES = {"float32": torch.float32}


def median_ms(funs, repeats):
    """funs: dict of functions, timed in turn. Returns the median time of each, in ms"""
    times = {name: [] for name in funs}
    for fun in funs.values():
        fun()  # warm-up, and first batch of the layer
    for _ in range(repeats):
        for name, fun in funs.items():
            t = time.perf_counter()
            fun()
            times[name].append(time.perf_counter() - t)
    return {name: 1000 * sorted(t)[len(t) // 2] for name, t in times.items()}


def layer_step(mode, p, K, dtype):
    layer = BatchNormSPDMeanMultivariateVariance(
        p,
        "affine_invariant",
        momentum=0.01,
        norm_and_bias_mode="parallel_transport",
        tensor_format="full",
        tensor_full_mode=mode,
        dtype=dtype,
    )
    X = random_SPD(p, K, cond=10, dtype=dtype)

    def step():
        layer(X.clone().requires_grad_()).sum().backward()

    return step


def layer_inference(mode, p, K, dtype):
    layer = BatchNormSPDMeanMultivariateVariance(
        p,
        "affine_invariant",
        momentum=0.01,
        norm_and_bias_mode="parallel_transport",
        tensor_format="full",
        tensor_full_mode=mode,
        dtype=dtype,
    )
    X = random_SPD(p, K, cond=10, dtype=dtype)
    for _ in range(3):
        layer(X)
    layer.eval()

    @torch.no_grad()
    def step():
        layer(X)

    return step


def normalization(mode, d, K, dtype):
    C = random_SPD(d, cond=100, dtype=dtype)
    W = InvSqrtmSPD.apply(C)
    S = torch.randn(K, d, dtype=dtype)

    def step():
        Sg = S.clone().requires_grad_()
        if mode == "sqrt":
            W_new = _rank_k_whitening_update(W, Sg, 0.1)
        else:
            Sc = Sg - Sg.mean(dim=0)
            W_new = InvSqrtmSPD.apply(0.9 * C + 0.1 * Sc.T @ Sc / (K - 1))
        W_new.sum().backward()

    return step


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--ps", type=int, nargs="*", default=PS)
    parser.add_argument("--ks", type=int, nargs="*", default=KS)
    parser.add_argument("--out", default="timing.json")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    out = []
    for dname, dtype in DTYPES.items():
        for p in args.ps:
            d = p * (p + 1) // 2
            for K in (K for K in args.ks if d > K - 1):
                funs = {}
                for name, mode in MODES.items():
                    funs[f"layer|{name}"] = layer_step(mode, p, K, dtype)
                    funs[f"inf|{name}"] = layer_inference(mode, p, K, dtype)
                for name, mode in (("EVD", "adaptive"), ("SQRT", "sqrt")):
                    funs[f"W|{name}"] = normalization(mode, d, K, dtype)
                row = {"dtype": dname, "p": p, "d": d, "K": K} | median_ms(
                    funs, args.repeats
                )
                out.append(row)
                print(row, flush=True)
    with open(os.path.join(RESULTS, args.out), "w") as f:
        json.dump(out, f, indent=1)
