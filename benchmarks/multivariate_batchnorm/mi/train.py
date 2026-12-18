"""
One run: one SPDNet for all training subjects of a data set, one fold of subjects, one seed.

Protocol of M. Gallet (evp4, spdnet-benchmark-demo): SGD with momentum 0.9 and a constant learning rate, no validation
during training, final model scored. Covariances multiplied by the scalar that gives the training trials a geometric
mean eigenvalue of 1. Batch norm common to all subjects (scope "pool") or one per subject (scope "subject": own
statistics, shared biases, batches of a single subject).

Known subjects (scopes "known_..."): training, validation and test trials of the same subjects (data.split_known).
"known_pool": one batch norm; "known_subject": one per subject, own statistics and own biases (GroupBN of M. Gallet);
"known_shared": own statistics, shared biases. As his grouped loaders, the batches have exactly min(batch, trials of the
subject) trials, and the incomplete last one is dropped. Scores "source_<policy>" only, by subject.

Scores of the final model on new validation and test subjects, always on the second half of their trials:
- "source": statistics of the training subjects, with the policies of bn_statistics.py (scope "pool" only);
- "adapted": statistics re-estimated on the first half of the trials of the subject, without labels, in one batch
  ("adapted_all", the score that selects the settings) or by batches of the training size ("adapted_batches"). With SQRT
  in scope "subject", the new subject takes the mean rotation Q of the training subjects. "adapted_identity": Q = I.

Hyperparameters (HP), alpha and beta are the ones of the working note mbn-1-layer:
sizes, outputs of the BiMaps; batch; lr; epochs; eps, threshold of ReEig; beta, momentum of the running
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
from models import Net, warm_up
from spdnet_datasets.core.normalize import geometric_scale

from yetanotherspdnet.nn.batchnorm_statistics import common_rotation, start_from


HP = {
    "sizes": [16],
    "batch": 32,
    "lr": 0.03,
    "epochs": 100,
    "eps": 1e-3,
    "beta": 0.1,
    "beta_tensor": None,
    "alpha": 0.1,
    "theta": 0.5,
    "scale": "1",
    "decay": False,
}
SCOPES = ("subject", "pool")
KNOWN = ("known_subject", "known_pool", "known_shared")
MAX_STEPS = int(os.environ.get("MBN_STEPS") or 0)  # for a trial, 0: no limit
SOURCE = ("running", "tensor", "batches", "all")


def make_batches(trials, domains, scope, size, generator):
    """
    trials in random batches of one subject each, or of all the subjects together in the scopes "pool". They have about
    size trials, exactly min(size, trials of the group) in the scopes of known subjects
    """
    pool = scope in ("pool", "known_pool")
    groups = [trials] if pool else [trials[domains[trials] == d] for d in np.unique(domains[trials])]
    batches = []
    for group in groups:
        group = group[torch.randperm(len(group), generator=generator).numpy()]
        if scope in KNOWN:
            own = min(size, len(group))
            batches += [group[i : i + own] for i in range(0, len(group) - own + 1, own)]
        else:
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
    ids = domains.cpu().numpy()
    optimizer = torch.optim.SGD(model.parameters(), lr=hp["lr"], momentum=0.9)
    batches = make_batches(parts["train"], ids, scope, hp["batch"], generator)
    steps = min(hp["epochs"] * len(batches), MAX_STEPS or math.inf)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps) if hp["decay"] else None
    blocks = range(len(model.batchnorms))
    losses, step = [], 0
    model.train()
    start = time.perf_counter()
    while step < steps:
        epoch = []
        for batch in batches[: steps - step]:
            for block in blocks:
                for layer in model.layers(block, ids[batch[0]]):
                    warm_up(layer, hp)
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(X[batch], domains[batch]), y[batch])
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            step += 1
            epoch.append(loss.item())
            if not math.isfinite(epoch[-1]):
                raise FloatingPointError(f"training loss {epoch[-1]} at step {step}")
        losses.append(float(np.mean(epoch)))
        batches = make_batches(parts["train"], ids, scope, hp["batch"], generator)
    return losses, (time.perf_counter() - start) / steps


@torch.no_grad()
def score(model, X, y, domains, parts, scope, size, generator):
    """({"val" or "test": {statistics: accuracy of each subject}}, average tr(Q) / d of SQRT over the subjects or None)"""
    ids = domains.cpu().numpy()
    trained = {k: v.clone() for k, v in model.named_buffers()}  # the parameters do not change here
    rotations, alignments = {}, []
    if scope == "subject":
        for block in range(len(model.batchnorms)):
            layers = [layer for d in np.unique(ids[parts["train"]]) for layer in model.layers(block, d)]
            if layers and getattr(layers[0], "is_sqrt", False):
                rotations[block], alignment = common_rotation(layers)
                alignments.append(alignment)

    def correct(policy, trials, batches, common=False):
        """with the statistics re-estimated on batches; all the trials are errors if these cannot be computed"""
        model.load_state_dict(trained, strict=False)
        for block, Q in rotations.items() if common else ():
            for layer in model.layers(block, ids[trials[0]]):
                start_from(layer, Q)
        try:
            reestimate(model, X, domains, batches, policy)
        except torch.linalg.LinAlgError:
            return np.zeros(len(trials), dtype=bool)
        model.eval()
        return is_correct(model, X[trials], y[trials], domains[trials])

    scores = {}
    for part in ("val", "test"):
        trials = [parts[part][ids[parts[part]] == d] for d in np.unique(ids[parts[part]])]
        scores[part] = {}
        if scope == "pool" or scope in KNOWN:
            batches = make_batches(parts["train"], ids, scope, size, generator)
            for policy in SOURCE:
                found = np.zeros(len(X), dtype=bool)
                found[parts[part]] = correct(policy, parts[part], batches)
                scores[part][f"source_{policy}"] = [found[own].mean().item() for own in trials]
        if scope in KNOWN:
            continue
        calibration = parts[{"val": "calib_val", "test": "calib"}[part]]
        for name, policy in (("adapted_all", "all"), ("adapted_batches", "batches"), ("adapted_identity", "all")):
            common = name != "adapted_identity"
            if not common and not rotations:
                continue
            scores[part][name] = []
            for own in trials:
                batches = make_batches(calibration[ids[calibration] == ids[own[0]]], ids, scope, size, generator)
                scores[part][name].append(correct(policy, own, batches, common).mean().item())
    return scores, float(np.mean(alignments)) if alignments else None


def train(dataset, scope, arm, fold, seed, hp, n_folds, device="cpu", own=False):
    """dataset: output of data.load. own: its covariances may be scaled in place, to save memory (one run per process)"""
    torch.manual_seed(seed)
    covs, labels, subjects, sessions = dataset
    if scope in KNOWN:
        parts = data.split_known(labels, subjects, sessions, fold)
    else:
        parts = data.split(labels, subjects, sessions, n_folds, fold)
    scale = geometric_scale(covs[parts["train"]])
    X = torch.from_numpy(np.multiply(covs, scale, out=covs if own else None)).to(device)
    y = torch.from_numpy(labels).long().to(device)
    domains = torch.from_numpy(np.unique(subjects, return_inverse=True)[1]).to(device)
    n_domains = None if scope in ("pool", "known_pool") else int(domains.max()) + 1
    bias_mode = "domain" if scope == "known_subject" else "shared"
    model = Net(arm, X.shape[-1], int(labels.max()) + 1, hp, n_domains, bias_mode).to(device)
    generator = torch.Generator().manual_seed(seed)
    losses, seconds = fit(model, X, y, domains, parts, scope, hp, generator)
    scores, alignment = score(model, X, y, domains, parts, scope, hp["batch"], generator)
    return scores | {
        "subjects": {part: np.unique(subjects[parts[part]]).tolist() for part in ("val", "test")},
        "train_loss": losses,
        "seconds_per_step": seconds,
        "alignment": alignment,
    }


def run(dataset, job, path, n_folds, own=False):
    """result of job = {"scope", "arm", "fold", "seed", "hp", ...} in the file path; a failed run has an "error" """
    torch.set_num_threads(1)
    device = os.environ.get("MBN_DEVICE", "cpu")
    start = time.perf_counter()
    try:
        out = train(dataset, *(job[k] for k in ("scope", "arm", "fold", "seed", "hp")), n_folds, device, own)
    except (FloatingPointError, torch.linalg.LinAlgError) as error:  # any other error is not a failure of the arm
        out = {"error": f"{type(error).__name__}: {error}"[:300]}
    gpu = torch.cuda.get_device_name() if device != "cpu" else None
    out |= {"seconds": time.perf_counter() - start, "machine": [platform.node(), gpu]}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.{os.getpid()}"
    with open(temporary, "w") as f:
        json.dump(job | out, f)
    os.replace(temporary, path)  # never a partial file
