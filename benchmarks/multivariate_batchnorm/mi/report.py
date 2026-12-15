"""
Tables of a study (study.py), from the final runs of the arms already finished: <data set>_<study>.csv and .md.

One row per arm: test accuracy with every statistics of train.py (mean over the subjects; ±: standard deviation over the
seeds of this mean), failed runs (they count 0), time per step, selected setting. Paired comparison to a reference arm
of the same scope on the score "adapted_all": mean difference, subjects where the arm is better, p-value of the Wilcoxon
signed-rank test on the subjects (accuracy of a subject averaged over the seeds).

Study main, PLANNED: the comparisons fixed in advance, with the correction of Holm in each scope and geometry. The
p-values of the table are not corrected.

Usage: python report.py STUDY --dataset BNCI2014_001 [--reference MEAN-AI] [--out DIR]
"""

import argparse
import csv
import os

import numpy as np
from scipy.stats import wilcoxon
from study import GEOMETRIES, SCORE, SEEDS, STUDIES, Study, variants
from train import SOURCE


SCORES = ("adapted_all", "adapted_batches", "adapted_identity", *(f"source_{p}" for p in SOURCE))
PLANNED = ("ADA", "LW", "MEAN")  # SQRT against each of them


def accuracies(results, score):
    """(seeds, subjects), in %. results: final runs, fold by fold; None if the scope does not have this score"""
    ok = [r for r in results if "error" not in r]
    if ok and score not in ok[0]["test"]:
        return None
    sizes = {r["fold"]: len(r["test"][score]) for r in ok}
    rows = []
    for seed in SEEDS:
        runs = [r for r in results if r["seed"] == seed]
        rows.append(
            np.concatenate([r["test"][score] if "error" not in r else np.zeros(sizes.get(r["fold"], 1)) for r in runs])
        )
    return 100 * np.array(rows)


def finished(study):
    """{(scope, label): final results}"""
    out = {}
    for scope in study.scopes:
        for arm in study.arms:
            if f"{scope} {arm}" not in study.selected:
                continue
            changes = variants(arm, study.final(scope, arm)[0]["hp"]) if study.name == "momentum" else [{}]
            for change in changes:
                jobs = study.final(scope, arm, change)
                if not study.missing(jobs):
                    label = ", ".join([arm, *(f"{k} {v:.2g}" for k, v in change.items())])
                    out[scope, label] = [study.result(job) for job in jobs]
    return out


def compare(results, reference):
    """(mean difference, subjects better, number of subjects, p-value), on SCORE"""
    a, b = (accuracies(r, SCORE) for r in (results, reference))
    if a.shape != b.shape:  # a fold failed for all the seeds
        return None
    delta = np.round(a.mean(0) - b.mean(0), 8)  # exact zeros for the ties
    return delta.mean(), int((delta > 0).sum()), len(delta), wilcoxon(delta).pvalue if delta.any() else 1.0


def holm(p):
    """p-values corrected by the method of Holm"""
    order, out, largest = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        largest = max(largest, min(1.0, (len(p) - rank) * p[i]))
        out[i] = largest
    return out


def rows_of(results, reference):
    for (scope, label), runs in results.items():
        hp, ok = runs[0]["hp"], [r for r in runs if "error" not in r]
        row = {"scope": scope, "arm": label}
        for score in SCORES:
            values = accuracies(runs, score)
            row[score] = "" if values is None else f"{values.mean():.1f} ± {values.mean(1).std(ddof=1):.1f}"
        base = results.get((scope, reference))
        test = compare(runs, base) if base and label != reference else None
        row |= {f"vs {reference}": "", "better": "", "p": ""}
        if test:
            row |= {f"vs {reference}": f"{test[0]:+.1f}", "better": f"{test[1]}/{test[2]}", "p": f"{test[3]:.2g}"}
        row["failed"] = len(runs) - len(ok)
        row["tr(Q)/d"] = (
            f"{np.mean([r['alignment'] for r in ok]):.2f}" if ok and ok[0].get("alignment") is not None else ""
        )
        row["ms/step"] = f"{1e3 * np.median([r['seconds_per_step'] for r in ok]):.1f}" if ok else ""
        row["setting"] = f"q={'-'.join(map(str, hp['sizes']))} " + " ".join(
            f"{k}={hp[k]:.2g}" if isinstance(hp[k], float) else f"{k}={hp[k]}" for k in hp if k != "sizes" and hp[k]
        )
        yield row


def planned(results):
    """lines of the planned comparisons"""
    for scope in sorted({scope for scope, _ in results}):
        for geometry in GEOMETRIES:
            arms = [results.get((scope, f"{kind}-{geometry}")) for kind in ("SQRT", *PLANNED)]
            tests = [compare(arms[0], other) for other in arms[1:]] if all(arms) else [None]
            if None in tests:
                continue
            for kind, test, p in zip(PLANNED, tests, holm([test[3] for test in tests])):
                yield (
                    f"- {scope}, SQRT-{geometry} - {kind}-{geometry}: {test[0]:+.1f} points, better for {test[1]}/{test[2]} "
                    f"subjects, p = {p:.2g} (Holm)"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--reference", default="MEAN-AI")
    parser.add_argument("--out", default=".")
    args = parser.parse_args()
    results = finished(Study(args.study, args.dataset))
    if args.study != "momentum":
        results = finished(Study("main", args.dataset, arms=[args.reference])) | results
    rows = list(rows_of(results, args.reference))
    if not rows:
        raise SystemExit("no finished arm")
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.dataset}_{args.study}")
    with open(f"{path}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    lines = [" | ".join(rows[0]), "|".join(["---"] * len(rows[0])), *(" | ".join(map(str, r.values())) for r in rows)]
    text = "\n".join(f"| {line} |" for line in lines) + "\n"
    if args.study == "main":
        text += "\n" + "\n".join(planned(results)) + "\n"
    with open(f"{path}.md", "w") as f:
        f.write(text)
    print(text)
