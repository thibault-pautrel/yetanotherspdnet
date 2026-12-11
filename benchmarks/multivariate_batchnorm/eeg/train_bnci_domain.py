"""
One SPDnet for all subjects of BNCI2014_001 (from export_bnci.py), one domain per subject.
The model is yetanotherspdnet.model.SPDnet with one batch norm after the first layer:
- "pool_<bn>": one batch norm for all subjects, batches mixing subjects;
- "dom_<bn>_<bias>": BatchNormSPDDomain, one batch norm per subject (running statistics per subject),
  bias shared by all subjects ("shared") or one per subject ("domain"), batches of a single subject;
with <bn> in "meanonly" (centring only, GAH mean, as in riemannian-fl-eeg), "scalar" (mean and scalar variance,
AI mean), and the full modes "LW" ("ledoit_wolf"), "ADA0" ("adaptive"), "ADA" ("adaptive_running"), "SQRT" ("sqrt")
"ADAS" ("adaptive_running" with the shrinkage theta toward the scalar normalization), "SCALF" (scalar normalization
with the full bias: "sqrt" with shrinkage 1) and "SQRTS" ("sqrt" with shrinkage theta, 0 or 1). Control "FIXB": SCALF
with the full bias frozen at its initial value. "DIAG": diagonal tensor, its bias initialized at I / sqrt(dim) as the
full one (instead of I).
Per subject: the stratified split 60/20/20 of train_bnci.py (same seeds, hence the same test trials).
One geometric scale fitted on all training trials, ReEig floor at the 15th percentile of the training spectrum
after the initial BiMap. Adam, learning rate halved after 10 epochs without a better validation score, training
stopped after `patience` such epochs, model of best validation score: accuracy, or loss with hp["select"] = "loss".
With hp["reestimate"], the model is also evaluated with the running statistics recomputed from all its training
trials (reestimate). With hp["precise"], the validation score of every epoch (scheduler and model selection) uses
these recomputed statistics, and "val"/"test" (running statistics) are those of the model so selected. "curve" and
"curve_loss" hold the validation scores used for the selection. Hyperparameters in HP (tune_bnci_domain.py and protocol_bnci.py tune them).
Results in results/bnci_domain/<arm>_seed<seed>.json, with the test accuracy of each subject
(or the error, if training fails).

Usage: python train_bnci_domain.py --data bnci2014_001.npz [--seeds 5] [--epochs 60] [--jobs 2]
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from yetanotherspdnet.functions.covariance import LedoitWolfCovariance, SampleVariance
from yetanotherspdnet.functions.spd_linalg import sym_kron_coordinates_action
from yetanotherspdnet.model import SPDnet
from yetanotherspdnet.nn.batchnorm import BatchNormSPDBase


RESULTS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "results", "bnci_domain"
)
FULL = {
    "batchnorm_type": "mean_var_multivariate",
    "batchnorm_mean_type": "affine_invariant",
    "batchnorm_norm_and_bias_mode": "parallel_transport",
    "batchnorm_tensor_format": "full",
}
BN = {
    # baselines: no BN, Brooks et al. 2019 (centring only, AI mean), Kobler et al. 2022 (AI mean and scalar variance;
    # with one BN per domain and a shared bias: SPDDSMBN)
    "none": {"batchnorm": False},
    "brooks": {
        "batchnorm_type": "mean_only",
        "batchnorm_mean_type": "affine_invariant",
    },
    "kobler": {
        "batchnorm_type": "mean_var_scalar",
        "batchnorm_mean_type": "affine_invariant",
    },
    # BN of riemannian-fl-eeg: centring only, GAH mean
    "meanonly": {
        "batchnorm_type": "mean_only",
        "batchnorm_mean_type": "geometric_arithmetic_harmonic",
        "batchnorm_norm_and_bias_mode": "whitening",
    },
    "scalar": {
        "batchnorm_type": "mean_var_scalar",
        "batchnorm_mean_type": "affine_invariant",
    },
    "LW": FULL | {"batchnorm_tensor_full_mode": "ledoit_wolf"},
    "ADA0": FULL | {"batchnorm_tensor_full_mode": "adaptive"},
    "ADA": FULL | {"batchnorm_tensor_full_mode": "adaptive_running"},
    "SQRT": FULL | {"batchnorm_tensor_full_mode": "sqrt"},
    "SQRTS": FULL | {"batchnorm_tensor_full_mode": "sqrt"},
    "ADAS": FULL | {"batchnorm_tensor_full_mode": "adaptive_running"},
    "SCALF": FULL
    | {"batchnorm_tensor_full_mode": "sqrt", "batchnorm_tensor_shrinkage": 1.0},
    "DIAG": FULL | {"batchnorm_tensor_format": "diagonal"},
    "FIXB": FULL
    | {"batchnorm_tensor_full_mode": "sqrt", "batchnorm_tensor_shrinkage": 1.0},
}
ARMS = tuple(f"pool_{bn}" for bn in BN) + tuple(
    f"dom_{bn}_{bias}" for bn in BN for bias in ("shared", "domain")
)
ADAPTIVE = ("ADA0", "ADA", "SQRT", "SQRTS", "ADAS", "SCALF")  # modes with a batch weight alpha
SHRUNK = ("SQRTS", "ADAS")  # modes with a shrinkage theta
HIDDEN = 16
# lr: Adam, batch: trials per batch, momentum: running statistics, alpha: batch weight of ADAPTIVE,
# theta: shrinkage of SHRUNK, hidden: size of the BiMap output, select: "acc" or "loss" (validation score)
# reestimate: also evaluate with the running statistics recomputed after training (see reestimate)
HP = {
    "lr": 1e-2,
    "batch": 32,
    "momentum": 0.1,
    "alpha": 0.1,
    "theta": 0.5,
    "epochs": 200,
    "patience": 30,
    "hidden": HIDDEN,
    "select": "acc",
}


def split(labels, subjects, seed):
    """per subject, the split of train_bnci.py"""
    parts = {"train": [], "val": [], "test": []}
    for s in np.unique(subjects):
        idx = np.flatnonzero(subjects == s)
        train, rest = train_test_split(
            idx, test_size=0.4, stratify=labels[idx], random_state=seed
        )
        val, test = train_test_split(
            rest, test_size=0.5, stratify=labels[rest], random_state=seed
        )
        for name, part in zip(parts, (train, val, test)):
            parts[name].append(part)
    return {name: np.concatenate(part) for name, part in parts.items()}


def batches(train, domains, single_domain, size):
    """batches of at most size training trials, of a single domain or mixing domains"""
    groups = (
        [train[domains[train] == d] for d in np.unique(domains)]
        if single_domain
        else [train]
    )
    out = []
    for group in groups:
        group = group[torch.randperm(len(group)).numpy()]
        out += [
            group[i : i + size]
            for i in range(0, len(group), size)
            if len(group[i : i + size]) >= 2
        ]
    return [out[i] for i in torch.randperm(len(out)).tolist()]


def set_statistics(module, Z):
    """
    Running statistics of a batch norm from all its training inputs Z: the layer's mean; mean_var_scalar: its
    dispersion at that mean; mean_var_multivariate: the covariance of the Fisher vectors at that mean, the sample
    variances (diagonal) or the Ledoit-Wolf estimate (full: close to the sample covariance with many trials,
    invertible with few), stored as the layer stores it. "sqrt" keeps the orthogonal factor Q of its trained whitening
    matrix: Q C^{-1/2}, so the normalized coordinates stay in the frame the bias and the head were trained in.
    "ledoit_wolf" keeps its running covariance, the average of the shrunk estimates of its training batches
    """
    mean = module.mean_fun(Z)
    module.running_mean = mean
    if hasattr(module, "running_std_scalar"):
        module.running_std_scalar = module.std_fun(Z, mean)
    if not hasattr(module, "fisher_vec_fun"):
        return
    S = module.fisher_vec_fun(Z, mean)
    if module.tensor_format == "diagonal":
        module.running_covTensor = SampleVariance.apply(S)
    elif module.tensor_full_mode == "ledoit_wolf":
        return
    elif module.is_sqrt:
        P, M = module.running_rotation, module.running_whiteTensor
        eye = torch.eye(module.dim, dtype=S.dtype)
        W = sym_kron_coordinates_action(sym_kron_coordinates_action(eye, P.T) @ M.T, P).T
        U, _, Vh = torch.linalg.svd(W)
        C = LedoitWolfCovariance.apply(S)
        w, V = torch.linalg.eigh(C)
        module.running_rotation = torch.eye(module.n_features, dtype=S.dtype)
        module.running_whiteTensor = (U @ Vh) @ (V / torch.sqrt(w)) @ V.T
        module.running_var = torch.trace(C) / module.dim
    else:
        module.running_covTensor = LedoitWolfCovariance.apply(S)


@torch.no_grad()
def reestimate(model, X, domains, train):
    """
    Running statistics of every batch norm recomputed after training from all its training inputs, without gradient
    ("precise" statistics, as in M. Gallet's technical review of the batch norm, 2026), see set_statistics
    """
    inputs = {}
    hooks = [
        module.register_forward_pre_hook(
            lambda m, args: inputs.setdefault(m, []).append(args[0])
        )
        for module in model.modules()
        if isinstance(module, BatchNormSPDBase)
    ]
    model.eval()
    model(X[train], domains[train])
    for hook in hooks:
        hook.remove()
    for module, Z in inputs.items():
        set_statistics(module, torch.cat(Z))


def run(job):
    data, arm, seed, hp, path = job
    if os.path.exists(path):
        return path
    try:
        out = train(data, arm, seed, hp)
    except Exception as error:  # noqa: BLE001
        out = {"arm": arm, "seed": seed, "hp": hp, "error": repr(error)}
    with open(path, "w") as f:
        json.dump(out, f)
    return path


def train(data, arm, seed, hp):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    covs, labels, subjects = data
    parts = split(labels, subjects, seed)
    scale = np.exp(-np.mean(np.log(np.linalg.eigvalsh(covs[parts["train"]]))))
    X = torch.from_numpy(covs * scale)
    y = torch.from_numpy(labels).long()
    domain_ids = np.searchsorted(np.unique(subjects), subjects)
    domains = torch.from_numpy(domain_ids)

    kind, bn = arm.split("_")[:2]
    options = {"batchnorm_momentum": hp["momentum"]}
    if bn in ADAPTIVE:
        options["batchnorm_tensor_adaptive_momentum"] = hp["alpha"]
    if bn in SHRUNK:
        options["batchnorm_tensor_shrinkage"] = hp["theta"]
    if kind == "dom":
        options["batchnorm_n_domains"] = len(np.unique(subjects))
        options["batchnorm_bias_mode"] = arm.split("_")[2]
    model = SPDnet(
        X.shape[-1],
        [hp.get("hidden", HIDDEN)],
        int(labels.max()) + 1,
        vec_type="vech",
        **({"batchnorm": True} | BN[bn]),
        **options,
    )
    if bn == "DIAG":
        for module in model.modules():
            if getattr(module, "tensor_format", None) == "diagonal":
                module.Tensorbias = torch.full(
                    (module.dim,), module.dim**-0.5, dtype=torch.float64
                )
    if bn == "FIXB":
        for name, p in model.named_parameters():
            if "Tensorbias" in name:
                p.requires_grad_(False)
    bimap, reeig = model.spdnet_layers[0], model.spdnet_layers[1]
    with torch.no_grad():
        reeig.eps = torch.quantile(
            torch.linalg.eigvalsh(bimap(X[parts["train"]])).flatten(), 0.15
        ).item()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=hp["lr"]
    )
    by_loss = hp.get("select", "acc") == "loss"
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min" if by_loss else "max", factor=0.5, patience=10
    )
    loss_fun = nn.CrossEntropyLoss()

    def correct(idx):
        model.eval()
        with torch.no_grad():
            return (model(X[idx], domains[idx]).argmax(1) == y[idx]).numpy()

    def validation():
        """(score to maximize, accuracy, loss) on the validation trials"""
        model.eval()
        with torch.no_grad():
            out = model(X[parts["val"]], domains[parts["val"]])
            loss = float(loss_fun(out, y[parts["val"]]))
            acc = float((out.argmax(1) == y[parts["val"]]).double().mean())
        return (-loss if by_loss else acc), acc, loss

    def snapshot():
        return {k: v.clone() for k, v in model.state_dict().items()}

    precise = hp.get("precise", False)
    best, curve, curve_loss, epoch_seconds, running = (-np.inf, None, 0, None), [], [], [], []
    for epoch in range(hp["epochs"]):
        if epoch - best[2] > hp["patience"]:
            break
        model.train()
        start = time.perf_counter()
        for batch in batches(
            parts["train"], domain_ids, kind == "dom", hp["batch"]
        ):
            optimizer.zero_grad()
            loss_fun(model(X[batch], domains[batch]), y[batch]).backward()
            optimizer.step()
        epoch_seconds.append(time.perf_counter() - start)
        score, acc_val, loss_val = validation()
        running.append((acc_val, loss_val))
        state, state_precise = snapshot(), None
        if precise:
            # the validation score with the statistics recomputed from the training trials
            reestimate(model, X, domains, parts["train"])
            score, acc_val, loss_val = validation()
            state_precise = snapshot()
            model.load_state_dict(state)
        scheduler.step(-score if by_loss else score)
        curve.append(acc_val)
        curve_loss.append(loss_val)
        if score > best[0]:
            best = (score, state, epoch, state_precise)
    model.load_state_dict(best[1])
    test = parts["test"]
    hits = correct(test)
    per_subject = {
        int(s): float(hits[subjects[test] == s].mean()) for s in np.unique(subjects)
    }
    out = {
        "arm": arm,
        "seed": seed,
        "hp": hp,
        "val": running[best[2]][0],
        "val_loss": running[best[2]][1],
        "test": float(hits.mean()),
        "test_subject": per_subject,
        "epoch": best[2],
        "curve": curve,
        "curve_loss": curve_loss,
        "epoch_seconds": float(np.median(epoch_seconds)),
        "seconds_to_best": float(np.sum(epoch_seconds[: best[2] + 1])),
    }
    if hp.get("reestimate") or precise:
        if precise:
            model.load_state_dict(best[3])
        else:
            reestimate(model, X, domains, parts["train"])
        out["val_reestimated"] = float(correct(parts["val"]).mean())
        hits = correct(test)
        out["test_reestimated"] = float(hits.mean())
        out["test_subject_reestimated"] = {
            int(s): float(hits[subjects[test] == s].mean()) for s in np.unique(subjects)
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="bnci2014_001.npz")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=HP["epochs"])
    parser.add_argument("--arms", nargs="*", default=ARMS)
    args = parser.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    npz = np.load(args.data)
    data = (npz["covariances"], npz["labels"], npz["subjects"])
    hp = HP | {"epochs": args.epochs}
    jobs = [
        (data, arm, seed, hp, os.path.join(RESULTS, f"{arm}_seed{seed}.json"))
        for seed in range(args.seeds)
        for arm in args.arms
    ]
    with Pool(args.jobs) as pool:
        for path in pool.imap_unordered(run, jobs):
            print(path, flush=True)
