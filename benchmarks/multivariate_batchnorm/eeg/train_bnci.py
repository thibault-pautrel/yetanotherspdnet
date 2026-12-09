"""
Intra-subject SPDNet on BNCI2014_001 (from export_bnci.py) with one batch norm after the first layer:
- "scalar": mean and scalar variance (BatchNormSPDMeanScalarVariance), the reference;
- "LW", "ADA0", "ADA", "SQRT": full multivariate, tensor_full_mode "ledoit_wolf", "adaptive",
  "adaptive_running", "sqrt" (names of the working note).
Model: BiMap(22, 16), ReEig, batch norm (AI mean), LogEig, Vech, Linear. The scalar layer cannot use the SKL
mean: its rescaling extrapolates the SKL curve beyond t = 1, which leaves the SPD cone.
Per subject: stratified split 60/20/20, geometric scale fitted on the training trials, ReEig floor at the
15th percentile of the training spectrum after the initial BiMap. Adam, learning rate halved on plateau,
model of best validation accuracy, test accuracy. Results in results/bnci/<arm>_s<subject>_seed<seed>.json.

Usage: python train_bnci.py --data bnci2014_001.npz [--seeds 5] [--jobs 2]
"""

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from yetanotherspdnet.nn.base import BiMap, LogEig, ReEig, Vech
from yetanotherspdnet.nn.batchnorm import (
    BatchNormSPDMeanMultivariateVariance,
    BatchNormSPDMeanScalarVariance,
)


RESULTS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "results", "bnci"
)
MEAN = "affine_invariant"
FULL = {
    "LW": "ledoit_wolf",
    "ADA0": "adaptive",
    "ADA": "adaptive_running",
    "SQRT": "sqrt",
}
ARMS = ("scalar", *FULL)
HIDDEN, EPOCHS, BATCH, LR = 16, 200, 32, 1e-2


def batchnorm(arm, n):
    if arm == "scalar":
        return BatchNormSPDMeanScalarVariance(n, MEAN, momentum=0.01)
    return BatchNormSPDMeanMultivariateVariance(
        n,
        MEAN,
        momentum=0.01,
        norm_and_bias_mode="parallel_transport",
        tensor_format="full",
        tensor_full_mode=FULL[arm],
    )


def reeig_floor(bimap, X):
    with torch.no_grad():
        return torch.quantile(torch.linalg.eigvalsh(bimap(X)).flatten(), 0.15).item()


def run(job):
    data, arm, subject, seed = job
    path = os.path.join(RESULTS, f"{arm}_s{subject}_seed{seed}.json")
    if os.path.exists(path):
        return path
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    covs, labels = data
    idx = np.arange(len(labels))
    train, rest = train_test_split(
        idx, test_size=0.4, stratify=labels, random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=labels[rest], random_state=seed
    )
    scale = np.exp(-np.mean(np.log(np.linalg.eigvalsh(covs[train]))))
    X = torch.from_numpy(covs * scale)
    y = torch.from_numpy(labels).long()
    n_classes = int(labels.max()) + 1

    bimap = BiMap(X.shape[-1], HIDDEN)
    model = nn.Sequential(
        bimap,
        ReEig(eps=reeig_floor(bimap, X[train])),
        batchnorm(arm, HIDDEN),
        LogEig(),
        Vech(),
        nn.Linear(HIDDEN * (HIDDEN + 1) // 2, n_classes, dtype=torch.float64),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=10
    )
    loss_fun = nn.CrossEntropyLoss()

    def accuracy(split):
        model.eval()
        with torch.no_grad():
            return (model(X[split]).argmax(1) == y[split]).double().mean().item()

    best, curve = (-1.0, None, 0), []
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(train))
        for start in range(0, len(train) - 1, BATCH):  # batches of at least 2 trials
            batch = torch.from_numpy(train)[order[start : start + BATCH]]
            if len(batch) < 2:
                continue
            optimizer.zero_grad()
            loss_fun(model(X[batch]), y[batch]).backward()
            optimizer.step()
        acc_val = accuracy(val)
        scheduler.step(acc_val)
        curve.append(acc_val)
        if acc_val > best[0]:
            best = (
                acc_val,
                {k: v.clone() for k, v in model.state_dict().items()},
                epoch,
            )
    model.load_state_dict(best[1])
    out = {
        "arm": arm,
        "subject": subject,
        "seed": seed,
        "val": best[0],
        "test": accuracy(test),
        "epoch": best[2],
        "curve": curve,
    }
    with open(path, "w") as f:
        json.dump(out, f)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="bnci2014_001.npz")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--subjects", type=int, nargs="*")
    parser.add_argument("--arms", nargs="*", default=ARMS)
    args = parser.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    npz = np.load(args.data)
    subjects = args.subjects or sorted(set(npz["subjects"].tolist()))
    jobs = [
        (
            (
                npz["covariances"][npz["subjects"] == s],
                npz["labels"][npz["subjects"] == s],
            ),
            arm,
            s,
            seed,
        )
        for seed in range(args.seeds)
        for s in subjects
        for arm in args.arms
    ]
    with Pool(args.jobs) as pool:
        for path in pool.imap_unordered(run, jobs):
            print(path, flush=True)
