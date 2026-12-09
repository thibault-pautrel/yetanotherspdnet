"""
Covariances of BNCI2014_001 (4-class motor imagery), as built by spdnet-datasets, saved to bnci2014_001.npz.
Run where moabb and spdnet-datasets are installed (it downloads the recordings on first use).

Usage: python export_bnci.py
"""

import numpy as np
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
from spdnet_datasets.moabb import MOABBCovariances


data = MOABBCovariances(
    BNCI2014_001(),
    MotorImagery(n_classes=4, fmin=8, fmax=32, resample=128),
    normalize=False,
)
np.savez_compressed(
    "bnci2014_001.npz",
    covariances=data.covs,
    labels=data.labels,
    subjects=data.subjects,
    sessions=data.sessions.astype(str),
)
print(data.covs.shape, data.classes)
