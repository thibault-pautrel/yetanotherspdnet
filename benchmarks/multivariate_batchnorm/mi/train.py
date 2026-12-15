"""
One run: one SPDNet for all training subjects of a data set, one fold of subjects, one seed.

Protocol of M. Gallet (evp4, spdnet-benchmark-demo): SGD with momentum 0.9 and a constant learning rate, no validation
during training, final model scored. Covariances multiplied by the scalar that gives the training trials a geometric
mean eigenvalue of 1. Batch norm common to all subjects (scope "pool") or one per subject (scope "subject": own
statistics, shared biases, batches of a single subject).

Scores of the final model on the validation and test subjects, always on the second half of their trials:
- "source": statistics of the training subjects, with the policies of bn_statistics.py (scope "pool" only);
- "adapted": statistics re-estimated on the first half of the trials of the subject, without labels, in one batch
  ("adapted_all", the score that selects the settings) or by batches of the training size ("adapted_batches").

Hyperparameters (HP), alpha and beta are the ones of the working note mbn-1-layer:
sizes, outputs of the BiMaps; batch; lr; steps, gradient steps; eps, threshold of ReEig; beta, momentum of the running
statistics; beta_tensor, the same for the tensor only (None: beta); alpha, weight of the batch (ADA, SQRT, SQRTR,
SCALF); theta, power of GBWBN; scale, total variance of the output at initialization, "1" or "q" (multivariate batch
norms); decay, cosine decay of the learning rate.
"""

import json
import math
import os
import platform
import time

import data
import numpy as np
import torch
from bn_statistics import reestimate
from models import REALIGN_EVERY, Net, alignment, realign, warm_up
from spdnet_datasets.core.normalize import geometric_scale


HP = {
    "sizes": [16],
    "batch": 32,
    "lr": 0.03,
    "steps": 6000,
    "eps": 1e-3,
    "beta": 0.1,
    "beta_tensor": None,
    "alpha": 0.1,
    "theta": 0.5,
    "scale": "1",
    "decay": False,
}
SCOPES = ("subject", "pool")
MAX_STEPS = int(os.environ.get("MBN_STEPS") or 10**9)  # for a trial
SOURCE, ADAPTED = ("running", "tensor", "batches", "all"), ("all", "batches")


def make_batches(trials, domains, scope, size, generator):
    """trials in batches of about size trials, of one subject each in scope "subject", in random order"""
    groups = [trials[domains[trials] == d] for d in np.unique(domains[trials])] if scope == "subject" else [trials]
    batches = []
    for group in groups:
        group = group[torch.randperm(len(group), generator=generator).numpy()]
        batches += np.array_split(group, max(1, round(len(group) / size)))
    return [batches[i] for i in torch.randperm(len(batches), generator=generator).tolist()]


def is_correct(model, X, y, domains):
    """for each trial, whether its class is found. A trial without finite output is an error"""
    try:
        out = model(X, domains)
    except torch.linalg.LinAlgError:
        if len(X) == 1:
            return np.zeros(1, dtype=bool)
        return np.concatenate(
            [is_correct(model, X[i : i + 1], y[i : i + 1], domains[i : i + 1]) for i in range(len(X))]
        )
    return ((out.argmax(1) == y) & out.isfinite().all(1)).cpu().numpy()


def fit(model, X, y, domains, parts, scope, hp, generator):
    """training; returns the training loss of each epoch and the seconds per step"""
    optimizer = torch.optim.SGD(model.parameters(), lr=hp["lr"], momentum=0.9)
    steps = min(hp["steps"], MAX_STEPS)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps) if hp["decay"] else None
    ids = domains.cpu().numpy()
    blocks = range(len(model.batchnorms))
    losses, step = [], 0
    model.train()
    start = time.perf_counter()
    while step < steps:
        epoch = []
        for batch in make_batches(parts["train"], ids, scope, hp["batch"], generator)[: steps - step]:
            layers = [(block, layer) for block in blocks for layer in model.layers(block, ids[batch[0]])]
            for _, layer in layers:
                warm_up(layer, hp)
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(X[batch], domains[batch]), y[batch])
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            step += 1
            if step % REALIGN_EVERY == 0:
                for block, layer in layers:
                    if model.realigned[block]:
                        realign(layer)
            epoch.append(loss.item())
            if not math.isfinite(epoch[-1]):
                raise FloatingPointError(f"training loss {epoch[-1]} at step {step}")
        losses.append(float(np.mean(epoch)))
    return losses, (time.perf_counter() - start) / steps


@torch.no_grad()
def score(model, X, y, domains, parts, scope, size, generator):
    """{"val" or "test": {statistics: accuracy of each subject}}"""
    ids = domains.cpu().numpy()
    trained = {k: v.clone() for k, v in model.state_dict().items()}

    def correct(policy, trials, batches):
        """with the statistics re-estimated on batches; all the trials are errors if these cannot be computed"""
        model.load_state_dict(trained)
        try:
            reestimate(model, X, domains, batches, policy)
        except torch.linalg.LinAlgError:
            return np.zeros(len(trials), dtype=bool)
        model.eval()
        return is_correct(model, X[trials], y[trials], domains[trials])

    scores = {}
    for part, calibration in (("val", parts["calib_val"]), ("test", parts["calib"])):
        trials = [parts[part][ids[parts[part]] == d] for d in np.unique(ids[parts[part]])]
        scores[part] = {}
        if scope == "pool":
            batches = make_batches(parts["train"], ids, scope, size, generator)
            for policy in SOURCE:
                found = np.zeros(len(X), dtype=bool)
                found[parts[part]] = correct(policy, parts[part], batches)
                scores[part][f"source_{policy}"] = [found[own].mean().item() for own in trials]
        for policy in ADAPTED:
            scores[part][f"adapted_{policy}"] = []
            for own in trials:
                batches = make_batches(calibration[ids[calibration] == ids[own[0]]], ids, scope, size, generator)
                scores[part][f"adapted_{policy}"].append(correct(policy, own, batches).mean().item())
    return scores


def train(dataset, scope, arm, fold, seed, hp, n_folds, device="cpu"):
    """dataset: output of data.load"""
    torch.manual_seed(seed)
    covs, labels, subjects, sessions = dataset
    parts = data.split(labels, subjects, sessions, n_folds, fold)
    scale = geometric_scale(covs[parts["train"]])
    X = torch.from_numpy(covs * scale).to(device)
    y = torch.from_numpy(labels).long().to(device)
    domains = torch.from_numpy(np.unique(subjects, return_inverse=True)[1]).to(device)
    n_domains = int(domains.max()) + 1 if scope == "subject" else None
    model = Net(arm, X.shape[-1], int(labels.max()) + 1, hp, n_domains).to(device)
    generator = torch.Generator().manual_seed(seed)
    losses, seconds = fit(model, X, y, domains, parts, scope, hp, generator)
    trained = np.unique(domains.cpu().numpy()[parts["train"]]) if scope == "subject" else [0]
    layers = [layer for block in range(len(model.batchnorms)) for d in trained for layer in model.layers(block, d)]
    alignments = [alignment(layer) for layer in layers if getattr(layer, "is_sqrt", False)]
    return score(model, X, y, domains, parts, scope, hp["batch"], generator) | {
        "subjects": {part: np.unique(subjects[parts[part]]).tolist() for part in ("val", "test")},
        "train_loss": losses,
        "seconds_per_step": seconds,
        "alignment": float(np.mean(alignments)) if alignments else None,
    }


def run(dataset, job, path, n_folds):
    """result of job = {"scope", "arm", "fold", "seed", "hp", ...} in the file path; a failed run has an "error" """
    torch.set_num_threads(1)
    device = os.environ.get("MBN_DEVICE", "cpu")
    start = time.perf_counter()
    try:
        out = train(dataset, *(job[k] for k in ("scope", "arm", "fold", "seed", "hp")), n_folds, device)
    except (FloatingPointError, torch.linalg.LinAlgError) as error:  # any other error is not a failure of the arm
        out = {"error": f"{type(error).__name__}: {error}"[:300]}
    gpu = torch.cuda.get_device_name() if device != "cpu" else None
    out |= {"seconds": time.perf_counter() - start, "machine": [platform.node(), gpu]}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.{os.getpid()}"
    with open(temporary, "w") as f:
        json.dump(job | out, f)
    os.replace(temporary, path)  # never a partial file
