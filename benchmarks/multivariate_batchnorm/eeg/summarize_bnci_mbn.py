"""
Summary of protocol_bnci.py: for each arm, the selected settings and, over the final seeds, the test accuracy with
the precise statistics and with the running ones, the epoch of the selected model, the seconds per epoch and the
seconds to the selected model (medians).

Usage: python summarize_bnci_mbn.py [--csv out.csv]
"""

import argparse
import json

import numpy as np

from protocol_bnci import BNS, FINAL_SEEDS, SCOPES, path, select


def summary(arm):
    _, hp = select(arm)
    if hp is None:
        return None
    runs = []
    for seed in FINAL_SEEDS:
        try:
            with open(path(arm, hp, seed)) as f:
                runs.append(json.load(f))
        except FileNotFoundError:
            pass
    runs = [r for r in runs if "error" not in r]
    if not runs:
        return None
    get = lambda k: np.array([r[k] for r in runs])
    return {
        "arm": arm,
        "lr": hp["lr"],
        "alpha": hp.get("alpha") if "_a" in path(arm, hp, 0) else None,
        "theta": hp.get("theta") if "_t" in path(arm, hp, 0) else None,
        "seeds": len(runs),
        "test": 100 * get("test_reestimated").mean(),
        "test_sd": 100 * get("test_reestimated").std(ddof=1) if len(runs) > 1 else 0.0,
        "test_running": 100 * get("test").mean(),
        "epoch": float(np.median(get("epoch"))),
        "s_epoch": float(np.median(get("epoch_seconds"))),
        "s_best": float(np.median(get("seconds_to_best"))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv")
    args = parser.parse_args()
    rows = [
        s
        for scope in SCOPES
        for bn in BNS
        if (s := summary(SCOPES[scope].format(bn))) is not None
    ]
    head = f"{'arm':22} {'lr':>7} {'alpha':>6} {'theta':>6} {'n':>3} {'test':>6} {'sd':>5} {'running':>8} {'epoch':>6} {'s/ep':>5} {'s_best':>7}"
    print(head)
    for r in rows:
        fmt = lambda v: f"{v:g}" if v is not None else "-"
        print(
            f"{r['arm']:22} {r['lr']:7g} {fmt(r['alpha']):>6} {fmt(r['theta']):>6} {r['seeds']:3d} "
            f"{r['test']:6.1f} {r['test_sd']:5.1f} {r['test_running']:8.1f} {r['epoch']:6.0f} {r['s_epoch']:5.1f} "
            f"{r['s_best']:7.0f}"
        )
    if args.csv:
        import csv

        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
