"""
Test accuracy of train_bnci.py: mean over seeds per subject, then mean and standard deviation over subjects.

Usage: python summarize_bnci.py
"""

import glob
import json
import os
from collections import defaultdict

import numpy as np
from train_bnci import ARMS, RESULTS


acc = defaultdict(lambda: defaultdict(list))
for path in glob.glob(os.path.join(RESULTS, "*.json")):
    with open(path) as f:
        r = json.load(f)
    acc[r["arm"]][r["subject"]].append(r["test"])
subjects = sorted({s for a in acc.values() for s in a})
print("subject " + " ".join(f"{a:>7}" for a in ARMS if a in acc))
for s in subjects:
    print(
        f"{s:>7} "
        + " ".join(f"{100 * np.mean(acc[a][s]):7.1f}" for a in ARMS if a in acc)
    )
means = {a: [np.mean(v) for v in acc[a].values()] for a in ARMS if a in acc}
print("   mean " + " ".join(f"{100 * np.mean(m):7.1f}" for m in means.values()))
print("    std " + " ".join(f"{100 * np.std(m):7.1f}" for m in means.values()))
print("   runs " + " ".join(f"{sum(map(len, acc[a].values())):7d}" for a in means))
