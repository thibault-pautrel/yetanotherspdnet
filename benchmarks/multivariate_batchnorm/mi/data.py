"""
Covariances of the motor-imagery data sets and cross-subject folds, both made by spdnet-datasets (MOABBDataset,
subject_fold_splits), and folds of known subjects.

Export (network on the first use): one <data set>.npz in --out, with the upper triangles of the covariances
(n_trials, n (n + 1) / 2), the labels, the subjects and the sessions. Band 8-32 Hz, 128 Hz, the window of the data set
in MOABB, sample covariance of the centred epochs.

Usage: python data.py --out DIR [--datasets BNCI2014_001 PhysionetMI]
"""

import argparse
import os

import numpy as np
from spdnet_datasets.moabb import subject_fold_splits


# n_folds: groups of subjects. BNCI2014_001: one subject per group (leave-one-subject-out).
# PhysionetMI: subjects 88, 92 and 100 have another sampling rate or trial count
DATASETS = {
    "BNCI2014_001": {"events": ["left_hand", "right_hand", "feet", "tongue"], "n_folds": 9},
    "PhysionetMI": {"events": ["left_hand", "right_hand", "hands", "feet"], "excluded": (88, 92, 100), "n_folds": 10,
                    # about twice the training trials of BNCI and a BiMap from 64 channels: shorter runs, 1 hour at most
                    "epochs": (10, 50)},
}
KNOWN_FOLDS = 5  # blocks of trials of each subject
# MNE configuration keys of the download folder of each data set
MNE_KEYS = ("BNCI", "EEGBCI")


def export(name, out):
    from spdnet_datasets.moabb import MOABBDataset

    for key in MNE_KEYS:
        os.environ.setdefault(f"MNE_DATASETS_{key}_PATH", os.environ["MNE_DATA"])
    events = DATASETS[name]["events"]
    dataset = MOABBDataset(
        name,
        paradigm_params={"events": events, "n_classes": len(events), "fmin": 8, "fmax": 32, "resample": 128},
        exclude_subjects=DATASETS[name].get("excluded", ()),
        keep="keep_covariance",
        data_dir=os.path.join(out, "cache"),
    )
    covs, n = dataset.covs, dataset.covs.shape[-1]
    for subject in np.unique(dataset.subjects):
        own = dataset.subjects == subject
        conditioning = np.linalg.cond(covs[own]).max()
        print(
            f"subject {subject}: trials per class {np.bincount(dataset.labels[own])}, conditioning {conditioning:.1e}"
        )
    sessions = np.asarray(dataset.sessions).astype(str)
    if name == "PhysionetMI":
        # MOABB stores the 3 runs left / right hand, then the 3 runs hands / feet: each type is a session for the folds,
        # otherwise the first half of the trials would have two classes only
        run_types = dataset.metadata["run"].to_numpy().astype(int) // 3
        sessions = np.array([f"{session}-{run_type}" for session, run_type in zip(sessions, run_types)])
    path = os.path.join(out, f"{name}.npz")
    np.savez_compressed(
        path,
        triangles=covs[:, *np.triu_indices(n)],
        n_channels=n,
        labels=dataset.labels,
        subjects=dataset.subjects,
        sessions=sessions,
    )
    print(f"{path}: {len(covs)} trials, {len(np.unique(dataset.subjects))} subjects, {n} channels, {dataset.classes}")


def load(path):
    """covariances (float64), labels, subjects, sessions"""
    data = np.load(path)
    n = int(data["n_channels"])
    rows, cols = np.triu_indices(n)
    covs = np.empty((len(data["labels"]), n, n))
    covs[:, rows, cols] = covs[:, cols, rows] = data["triangles"]
    return covs, data["labels"], data["subjects"], data["sessions"]


def split(labels, subjects, sessions, n_folds, fold):
    """
    Fold of subjects: {"train", "val", "test", "calib_val", "calib"}, indices of trials. Group fold is tested, the next
    one is for validation. calib_val and calib: trials used without labels for the adaptation to the validation and
    test subjects, the first half of each session
    """
    return subject_fold_splits(labels, subjects, sessions, n_folds)[f"subject_fold_{fold}"]


def split_known(labels, subjects, sessions, fold):
    """
    Fold of known subjects: {"train", "val", "test"}, indices of trials, every subject in each part. As M. Gallet for
    CI4R: the trials of each (subject, session, class), in recording order, are cut into KNOWN_FOLDS contiguous blocks;
    block fold is tested, the next one is for validation
    """
    block = np.empty(len(labels), dtype=int)
    cells = np.array([f"{s}/{session}/{y}" for s, session, y in zip(subjects, sessions, labels)])
    for cell in np.unique(cells):
        for k, trials in enumerate(np.array_split(np.flatnonzero(cells == cell), KNOWN_FOLDS)):
            block[trials] = k
    val = (fold + 1) % KNOWN_FOLDS
    return {
        "train": np.flatnonzero((block != fold) & (block != val)),
        "val": np.flatnonzero(block == val),
        "test": np.flatnonzero(block == fold),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.datasets:
        export(name, args.out)
