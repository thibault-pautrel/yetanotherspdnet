"""
Tables of a study (study.py), from the final runs of the arms already finished: <data set>_<study>.csv and .md.

One row per arm: test accuracy with every statistics of train.py (mean over the subjects; ±: standard deviation over the
seeds of this mean), failed runs (they count 0), time per step, selected setting. Paired comparison to a reference arm
of the same scope on the score of the selection (study.score_of): mean difference, subjects where the arm is better,
p-value of the Wilcoxon signed-rank test on the subjects (accuracy of a subject averaged over the seeds, and over the
folds for known subjects).

Studies main and known, PLANNED: the comparisons fixed in advance, with the correction of Holm in each scope and
geometry. Study known: each arm with one batch norm per subject against the same with a single one, with the correction
of Holm over the SKL arms and over the others. Study controls, CONTROLS: own classifiers against own biases, then own
against shared biases, with the correction of Holm in each list. The p-values of the table are not corrected.

Usage: python report.py STUDY --dataset BNCI2014_001 [--reference MEAN-AI] [--out DIR]
"""

import argparse
import csv
import os

import numpy as np
from scipy.stats import wilcoxon
from study import GEOMETRIES, SEEDS, STUDIES, Study, score_of, variants
from train import KNOWN, SOURCE


SCORES = ("adapted_all", "adapted_batches", "adapted_identity", *(f"source_{p}" for p in SOURCE))
PLANNED = {"main": ("SQRT", "ADA", "LW", "MEAN"), "known": ("SQRTR", "ADA", "LW", "MEAN")}  # the first against the others
CONTROLS = (
    [
        (("known_subject", a), ("known_subject", b))
        for a, b in (
            ("SCALF-SKL", "MEAN-SKL-head"),
            ("SCALF-AI", "SCAL-AI-head"),
            ("MEAN-SKL-head", "MEAN-SKL"),
            ("MEAN-SKL-head", "NONE-head"),
        )
    ],
    [(("known_subject", a), ("known_shared", a)) for a in ("MEAN-SKL", "SCALF-SKL", "ADA-SKL", "SQRTR-SKL")],
)


def accuracies(results, score):
    """(seeds, subjects), in %. results: final runs, fold by fold; None if the scope does not have this score"""
    ok = [r for r in results if "error" not in r]
    if ok and score not in ok[0]["test"]:
        return None
    sizes = {r["fold"]: len(r["test"][score]) for r in ok}
    join = (lambda rows: np.mean(rows, 0)) if results[0]["scope"] in KNOWN else np.concatenate  # same subjects, or not
    rows = []
    for seed in SEEDS:
        runs = [r for r in results if r["seed"] == seed]
        failed = {r["fold"]: np.zeros(sizes.get(r["fold"], max(sizes.values(), default=1))) for r in runs}
        rows.append(join([failed[r["fold"]] if "error" in r else r["test"][score] for r in runs]))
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
    """(mean difference, subjects better, number of subjects, p-value), on the score of the selection"""
    a, b = (accuracies(r, score_of(r[0]["scope"])) for r in (results, reference))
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


def describe(hp):
    return f"q={'-'.join(map(str, hp['sizes']))} " + " ".join(
        f"{k}={hp[k]:.2g}" if isinstance(hp[k], float) else f"{k}={hp[k]}" for k in hp if k != "sizes" and hp[k]
    )


def rows_of(results, reference):
    for (scope, label), runs in results.items():
        ok, settings = [r for r in runs if "error" not in r], []
        for hp in (r["hp"] for r in runs):
            if hp not in settings:  # known subjects: one setting per test fold
                settings.append(hp)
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
        row["setting"] = "; ".join(map(describe, settings))
        yield row


def line(name, test, p):
    return f"- {name}: {test[0]:+.1f} points, better for {test[1]}/{test[2]} subjects, p = {p:.2g} (Holm)"


def controls(results):
    """lines of the comparisons of the study controls"""
    for pairs in CONTROLS:
        tests = {(a, b): compare(results[a], results[b]) for a, b in pairs if a in results and b in results}
        tests = {pair: test for pair, test in tests.items() if test}
        for ((a, b), test), p in zip(tests.items(), holm([test[3] for test in tests.values()])):
            yield line(f"{' '.join(a)} - {' '.join(b)}", test, p)


def planned(results, study):
    """lines of the planned comparisons"""
    first, *others = PLANNED[study]
    for scope in sorted({scope for scope, _ in results}):
        for geometry in GEOMETRIES:
            arms = [results.get((scope, f"{kind}-{geometry}")) for kind in (first, *others)]
            tests = [compare(arms[0], other) for other in arms[1:]] if all(arms) else [None]
            if None in tests:
                continue
            for kind, test, p in zip(others, tests, holm([test[3] for test in tests])):
                yield line(f"{scope}, {first}-{geometry} - {kind}-{geometry}", test, p)
    arms = [arm for scope, arm in results if scope == "known_subject" and ("known_pool", arm) in results]
    for skl in (False, True):  # with 9 subjects, p >= 0.004: no significant difference with more than 12 tests
        tests = {
            arm: compare(results["known_subject", arm], results["known_pool", arm]) for arm in arms if ("SKL" in arm) == skl
        }
        tests = {arm: test for arm, test in tests.items() if test}
        for (arm, test), p in zip(tests.items(), holm([test[3] for test in tests.values()])):
            yield line(f"{arm}, known_subject - known_pool", test, p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--reference", default="MEAN-AI")
    parser.add_argument("--out", default=".")
    args = parser.parse_args()
    results = finished(Study(args.study, args.dataset, KNOWN if args.study == "known" else None))
    if args.study == "controls":
        compared = {key for pairs in CONTROLS for pair in pairs for key in pair}
        results = {k: r for k, r in finished(Study("known", args.dataset)).items() if k in compared} | results
    elif args.study not in ("momentum", "known"):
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
    if args.study in PLANNED:
        text += "\n" + "\n".join(planned(results, args.study)) + "\n"
    if args.study == "controls":
        text += "\n" + "\n".join(controls(results)) + "\n"
    with open(f"{path}.md", "w") as f:
        f.write(text)
    print(text)
