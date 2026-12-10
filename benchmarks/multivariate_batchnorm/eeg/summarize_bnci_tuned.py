"""
Results of tune_bnci_domain.py: the tuning scores (mean validation accuracy over the tuning seeds), the selected
settings, and the test accuracy of the final runs per subject (mean over the seeds), with its mean and standard
deviation over the subjects and the standard deviation over the seeds of the mean over the subjects.

Usage: python summarize_bnci_tuned.py
"""

import glob
import json
import os
from collections import defaultdict

import numpy as np
from tune_bnci_domain import BNS, FINAL_SEEDS, RESULTS, TUNING_SEEDS, needed


runs = defaultdict(list)
for p in glob.glob(os.path.join(RESULTS, "*.json")):
    with open(p) as f:
        r = json.load(f)
    if "error" in r:
        print(f"{os.path.basename(p)}: {r['error'][:80]}")
        continue
    runs[r["arm"]].append(r)

print("tuning: mean validation accuracy (%) over the tuning seeds")
for arm in sorted(runs):
    cells = defaultdict(list)
    for r in runs[arm]:
        if r["seed"] in TUNING_SEEDS:
            hp = r["hp"]
            cells[(hp["lr"], hp["batch"], hp["momentum"], hp["alpha"], hp.get("theta", 0))].append(r["val"])
    for cell, accs in sorted(cells.items()):
        theta = f"theta {cell[4]:<4g} " if arm.split("_")[1] == "SQRTS" else ""
        print(f"  {arm:22s} lr {cell[0]:<8g} batch {cell[1]:<4d} momentum {cell[2]:<6g} "
              f"alpha {cell[3]:<6g} {theta}{100 * np.mean(accs):5.1f} ({len(accs)} seeds)")

_, selected = needed(BNS)
print("\nselected:", json.dumps(selected))

print("\ntest accuracy (%), final seeds")
arms = [f"dom_{bn}_{bias}" for bias in ("domain", "shared") for bn in BNS]
subjects = sorted({int(s) for r in runs[arms[0]] for s in r.get("test_subject", {})})
print(f"{"arm":>24s} " + " ".join(f"{s:>5d}" for s in subjects) + "   mean  std/subj  std/seed  runs")
lines = []
for arm in arms:
    finals = [r for r in runs[arm] if r["seed"] in FINAL_SEEDS]
    # one line per theta for SQRTS (the selected one and the earlier ones)
    for theta in sorted({r["hp"].get("theta", 0) for r in finals}):
        name = f"{arm} t{theta:g}" if arm.split("_")[1] == "SQRTS" else arm
        lines.append((name, [r for r in finals if r["hp"].get("theta", 0) == theta]))
for arm, finals in lines:
    per_subject = [np.mean([r["test_subject"][str(s)] for r in finals]) for s in subjects]
    per_seed = [r["test"] for r in finals]
    print(f"{arm:>24s} " + " ".join(f"{100 * m:5.1f}" for m in per_subject)
          + f" {100 * np.mean(per_subject):6.1f} {100 * np.std(per_subject):8.1f} "
          f"{100 * np.std(per_seed):8.1f} {len(finals):5d}")
