"""
Covariances of PhysionetMI (motor imagery, 4 classes: left hand, right hand, both hands, feet), as built by
spdnet-datasets, for 106 subjects (88, 92 and 100 excluded: other sampling rate or trial count).
Saved to physionet_mi.npz in compact form: upper triangles in float32 (about 80 MB), see unpack.
Run where moabb and spdnet-datasets are installed (it downloads the recordings on first use).

Usage: python export_physionet.py
"""

import numpy as np


EXCLUDED = (88, 92, 100)


def unpack(path, out):
    """physionet_mi.npz (compact) to out, in the format of export_bnci.py (full covariances in float64)"""
    data = np.load(path)
    n = int(data["n_channels"])
    rows, cols = np.triu_indices(n)
    covs = np.zeros((len(data["labels"]), n, n))
    covs[:, rows, cols] = data["triangles"]
    covs[:, cols, rows] = data["triangles"]
    np.savez(out, covariances=covs, labels=data["labels"], subjects=data["subjects"], sessions=data["sessions"])


if __name__ == "__main__":
    from moabb.datasets import PhysionetMI
    from moabb.paradigms import MotorImagery
    from spdnet_datasets.moabb import MOABBCovariances

    dataset = PhysionetMI(imagined=True, executed=False)
    dataset.subject_list = [s for s in dataset.subject_list if s not in EXCLUDED]
    events = ["left_hand", "right_hand", "hands", "feet"]
    data = MOABBCovariances(
        dataset,
        MotorImagery(events=events, n_classes=4, fmin=8, fmax=32, resample=128),
        normalize=False,
    )
    n = data.covs.shape[-1]
    rows, cols = np.triu_indices(n)
    np.savez_compressed(
        "physionet_mi.npz",
        triangles=data.covs[:, rows, cols].astype(np.float32),
        n_channels=n,
        labels=data.labels,
        subjects=data.subjects,
        sessions=data.sessions.astype(str),
    )
    print(data.covs.shape, data.classes, len(np.unique(data.subjects)))
