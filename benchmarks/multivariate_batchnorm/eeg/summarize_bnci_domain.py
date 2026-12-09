"""
Test accuracy of train_bnci_domain.py: per subject, mean over seeds, then mean and standard deviation over subjects.

Usage: python summarize_bnci_domain.py
"""

import glob
import json
import os
from collections import defaultdict

import numpy as np
from train_bnci_domain import ARMS, RESULTS


acc = defaultdict(lambda: defaultdict(list))
runs = defaultdict(int)
for path in glob.glob(os.path.join(RESULTS, "*.json")):
    with open(path) as f:
        r = json.load(f)
    if "error" in r:
        print(f"{r['arm']} seed {r['seed']}: {r['error'][:80]}")
        continue
    runs[r["arm"]] += 1
    for subject, value in r["test_subject"].items():
        acc[r["arm"]][int(subject)].append(value)
arms = [a for a in ARMS if a in acc]
subjects = sorted({s for a in acc.values() for s in a})
width = max(map(len, arms))
print(
    f"{'subject':>{width}} "
    + " ".join(f"{s:>5}" for s in subjects)
    + "   mean   std  runs"
)
for a in arms:
    means = [np.mean(acc[a][s]) for s in subjects]
    print(
        f"{a:>{width}} "
        + " ".join(f"{100 * m:5.1f}" for m in means)
        + f" {100 * np.mean(means):6.1f} {100 * np.std(means):5.1f} {runs[a]:5d}"
    )
