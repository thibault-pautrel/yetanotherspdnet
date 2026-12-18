"""
Studies of the batch norms on the motor-imagery data sets: the runs still needed, the selections, the state.

Every arm is tuned with the same budget, as M. Gallet (evp4, then s2):
1. draws: N_DRAWS settings drawn once per data set (draws), the same for all arms, one run each, on the fold and with
   the seed drawn with the setting. The score is the validation accuracy on the adapted subjects ("adapted_all"), minus
   the mean score of the fold over the arms of the study (some subjects are easier than others);
2. confirmation: the TOP best settings on CONFIRMATION folds, with one seed per fold; the best mean is selected;
3. final: the selected setting on every fold with every seed of SEEDS.
A failed run scores 0. The selection of an arm is written in selected_<study>_<scope>.json and never changes afterwards.

Study known (subjects seen in training), as the group batch norms of M. Gallet (make_groupbn.py, CI4R): 48 draws, then
one selection per test fold k, without any score computed on its test trials. The validation trials of fold k - 1 are
the test trials of fold k, so only the other folds are used: the TOP best draws on these folds are run on each of them
with every seed of SEEDS, the best mean validation accuracy ("source_batches") is selected, and its runs on fold k
give the test score.

Studies (arms: models.py):
- main: the batch norms, one block, BiMap -> BN -> ReEig;
- placement: some of them after ReEig;
- transport: parallel transport instead of whitening, for the full batch norms;
- options: no learned mean, Kronecker bias;
- momentum: the selected settings of main with other momenta of the running statistics (variants);
- known: known subjects, one batch norm per subject with its own biases (scope "known_subject"), or a single one
  ("known_pool");
- controls, after the draws of known: does the gain of the own biases come from a classifier fitted to each subject? One
  linear classifier per subject (-head) in "known_subject"; own statistics but shared biases in "known_shared".
The default scope of the others is "subject", one batch norm per subject. It is "pool" for momentum: a new subject has no
running statistics of its own.

Usage: python study.py status|select|run STUDY --dataset BNCI2014_001 [--scopes subject pool] [--arms ...] [--jobs N]
status: runs to go; select: selected settings; run: the whole study on this machine (on HTCondor: condor/submit.sh).
Folders: $MBN_DATA (data.py), $MBN_RESULTS.
"""

import argparse
import json
import math
import os
import random
import sys
from multiprocessing import get_context

import numpy as np
from data import DATASETS, KNOWN_FOLDS
from models import parse
from train import HP, KNOWN, MAX_STEPS, SCOPES, run


DATA = os.environ.get("MBN_DATA", "data")
RESULTS = os.environ.get("MBN_RESULTS", "results")
KINDS = ("MEAN", "DIAG", "LW", "ADA", "SQRT", "SQRTR", "SCALF")
GEOMETRIES = ("AI", "SKL")
STUDIES = {
    "main": (
        *("NONE", "SCAL-AI", "GBWBN"),
        *(f"{kind}-{g}" for kind in KINDS for g in GEOMETRIES),
        *("DIAG-AI-raw", "DIAG-SKL-raw", "SCALF-SKL-dim"),
    ),
    "placement": tuple(f"{kind}-{g}-after" for kind in ("MEAN", "LW", "SQRT", "SCALF") for g in GEOMETRIES),
    "transport": tuple(f"{kind}-{g}-transport" for kind in ("LW", "ADA", "SQRT", "SQRTR") for g in GEOMETRIES),
    "options": tuple(f"{kind}-{g}-{o}" for o in ("nomean", "kron") for kind in ("SQRT", "SCALF") for g in GEOMETRIES),
    "momentum": tuple(f"{kind}-{g}" for kind in ("MEAN", "LW", "SQRT", "SCALF") for g in GEOMETRIES),
    "known": (
        *("NONE", "SCAL-AI", "GBWBN"),
        *(f"{kind}-{g}" for kind in ("MEAN", "LW", "ADA", "SQRT", "SQRTR", "SCALF") for g in GEOMETRIES),
    ),
    "controls": ("NONE-head", "MEAN-SKL-head", "SCAL-AI-head", "MEAN-SKL", "SCALF-SKL", "ADA-SKL", "SQRTR-SKL"),
}

N_DRAWS, TOP, CONFIRMATION = 48, 3, 3
SEEDS = (1101, 2202, 3303)
# outputs of the BiMaps, for 22 and 64 channels, with one and two blocks: as many draws for each
SIZES = {
    ("BNCI2014_001", 1): ([8], [12], [16], [20]),
    ("BNCI2014_001", 2): ([16, 8], [20, 8], [16, 12], [20, 12]),
    ("PhysionetMI", 1): ([8], [16], [24], [32]),
    ("PhysionetMI", 2): ([24, 8], [32, 8], [24, 16], [32, 16]),
}


def score_of(scope):
    """name of the score that selects the settings and compares the arms"""
    return "source_batches" if scope in KNOWN else "adapted_all"


def draws(dataset, n_blocks, known=False):
    """the settings of a data set, [(hp, fold, seed)]"""
    rng = random.Random(f"20261215-{dataset}-{n_blocks}{'-known' if known else ''}")
    n_folds = KNOWN_FOLDS if known else DATASETS[dataset]["n_folds"]
    # known subjects: at most 64, as CI4R. Larger batches would drop up to 1/4 of the trials of a subject
    batches = (16, 32, 48, 64) if known else (16, 32, 48, 64, 96, 128, 256)

    def balanced(values):
        values = [values[i % len(values)] for i in range(N_DRAWS)]
        rng.shuffle(values)
        return values

    def log_uniform(low, high):
        return math.exp(rng.uniform(math.log(low), math.log(high)))

    return [
        (
            HP
            | {
                "sizes": sizes,
                "batch": rng.choice(batches),
                "lr": log_uniform(1e-3, 0.3),
                "epochs": rng.randint(*DATASETS[dataset].get("epochs", (40, 150))),
                "eps": log_uniform(1e-5, 0.1),
                "beta": log_uniform(0.01, 0.5),
                "alpha": log_uniform(0.01, 0.9),
                "theta": rng.choice((0.5, 1.0)),
                "scale": rng.choice(("1", "q")),
            },
            fold,
            rng.randrange(10**6),
        )
        for sizes, fold in zip(balanced(SIZES[dataset, n_blocks]), balanced(range(n_folds)))
    ]


def variants(arm, hp):
    """changes of the setting hp in the study momentum: beta, beta / 10 and / 100, / sqrt(d) for the tensor only"""
    beta, n = 0.1, hp["sizes"][-1]
    changes = [{"beta": beta}, {"beta": beta / 10}, {"beta": beta / 100}, {"beta": beta, "decay": True}]
    if parse(arm)[0][0] != "MEAN":
        changes.append({"beta": beta, "beta_tensor": beta / (n * (n + 1) / 2) ** 0.5})
    return changes


class Study:
    """runs of one study of one data set"""

    def __init__(self, name, dataset, scopes=None, arms=None):
        self.name, self.dataset = name, dataset
        self.known = name in ("known", "controls")
        self.n_folds = KNOWN_FOLDS if self.known else DATASETS[dataset]["n_folds"]
        default = {"momentum": ("pool",), "known": KNOWN[:2], "controls": ("known_subject", "known_shared")}
        self.scopes = scopes or default.get(name, ("subject",))
        assert all((scope in KNOWN) == self.known for scope in self.scopes), f"scopes of {name}: {self.scopes}"
        self.arms = arms or STUDIES[name]
        self.results = {}  # files already read
        self.selected = {}
        for scope in self.scopes:
            if os.path.exists(self.selected_path(scope)):
                with open(self.selected_path(scope)) as f:
                    self.selected |= {f"{scope} {arm}": row for arm, row in json.load(f).items()}

    def selected_path(self, scope):
        study = "main" if self.name == "momentum" else self.name
        return os.path.join(RESULTS, self.dataset, f"selected_{study}_{scope}.json")

    def arms_of(self, scope):
        """known subjects: no batch norm in known_pool only, as M. Gallet; controls: own classifiers in known_subject only"""
        if self.name == "controls":
            return [arm for arm in self.arms if arm.endswith("-head") == (scope == "known_subject")]
        return [arm for arm in self.arms if arm != "NONE" or not self.known or scope == "known_pool"]

    def draws(self, arm):
        return draws(self.dataset, len(parse(arm)), self.known)

    def job(self, scope, arm, draw, fold, seed, change=None):
        hp = self.draws(arm)[draw][0] | (change or {})
        return {"scope": scope, "arm": arm, "draw": draw, "change": change or {}, "fold": fold, "seed": seed, "hp": hp}

    def path(self, job):
        change = "".join(f"_{k}{v:.3g}" for k, v in job["change"].items())
        if MAX_STEPS:  # trial
            change += f"_steps{MAX_STEPS}"
        name = f"draw{job['draw']:02d}{change}_fold{job['fold']}_seed{job['seed']}.json"
        return os.path.join(RESULTS, self.dataset, job["scope"], job["arm"].replace(">", "+"), name)

    def result(self, job):
        """result of a run, None if it is not done"""
        path = self.path(job)
        if path not in self.results:
            if not os.path.exists(path):
                return None
            with open(path) as f:
                self.results[path] = json.load(f)
        return self.results[path]

    def missing(self, jobs):
        return [job for job in jobs if self.result(job) is None]

    def validation(self, job):
        """validation accuracy of a finished run, None for a failed one"""
        result = self.result(job)
        return None if "error" in result else float(np.mean(result["val"][score_of(job["scope"])]))

    def drawn(self, scope, arm):
        return [self.job(scope, arm, i, fold, seed) for i, (_, fold, seed) in enumerate(self.draws(arm))]

    def final(self, scope, arm, change=None):
        """runs of the selected setting, or of the one selected for each test fold"""
        draw = self.selected[f"{scope} {arm}"]["draw"]
        by_fold = draw if self.known else [draw] * self.n_folds
        return [self.job(scope, arm, i, fold, seed, change) for fold, i in enumerate(by_fold) for seed in SEEDS]

    def fold_means(self, scopes):
        """mean validation accuracy of the successful draws of the arms on each fold"""
        scores = {}
        for job in (job for scope in scopes for arm in self.arms_of(scope) for job in self.drawn(scope, arm)):
            if self.result(job) and self.validation(job) is not None:
                scores.setdefault(job["fold"], []).append(self.validation(job))
        return {fold: np.mean(values) for fold, values in scores.items()}

    def mean_validation(self, scope, arm, draw, folds):
        """mean validation accuracy of a setting over folds and SEEDS, a failed run counts 0"""
        jobs = [self.job(scope, arm, draw, fold, seed) for fold in folds for seed in SEEDS]
        return float(np.mean([self.validation(job) or 0.0 for job in jobs]))

    def stage_known(self, scope):
        """as stage, for the study known"""
        arms = self.arms_of(scope)
        todo = {arm: self.missing(self.drawn(scope, arm)) for arm in arms if f"{scope} {arm}" not in self.selected}
        # the mean of a fold needs all the arms of all the scopes
        if todo and any(self.missing(self.drawn(s, arm)) for s in self.scopes for arm in self.arms_of(s)):
            return {arm: ("draws", todo.get(arm, [])) for arm in arms}
        # controls: the mean of known, to rank the draws as it does
        reference = Study("known", self.dataset) if self.name == "controls" else self
        level, out = reference.fold_means(reference.scopes) if todo else {}, {}
        for arm in arms:
            if arm in todo:
                jobs = [job for job in self.drawn(scope, arm) if self.validation(job) is not None]
                jobs.sort(key=lambda job: level[job["fold"]] - self.validation(job))
                clean = [[j for j in range(self.n_folds) if j != (k - 1) % self.n_folds] for k in range(self.n_folds)]
                top = [[job["draw"] for job in jobs if job["fold"] in folds][:TOP] or [0] for folds in clean]
                cells = sorted({(i, fold) for tops, folds in zip(top, clean) for i in tops for fold in folds})
                missing = self.missing([self.job(scope, arm, i, fold, seed) for i, fold in cells for seed in SEEDS])
                if missing:
                    out[arm] = ("selection", missing)
                    continue
                means = [[self.mean_validation(scope, arm, i, folds) for i in tops] for tops, folds in zip(top, clean)]
                best = [tops[int(np.argmax(m))] for tops, m in zip(top, means)]
                self.select(scope, arm, best, {"top": top, "validation": means})
            out[arm] = ("final", self.missing(self.final(scope, arm)))
        return out

    def stage(self, scope):
        """{arm: (stage, runs to do)}, after the selections that can be made"""
        if self.known:
            return self.stage_known(scope)
        if self.name == "momentum":
            absent = [arm for arm in self.arms if f"{scope} {arm}" not in self.selected]
            assert not absent, f"not selected yet in the study main: {absent}"
            out = {}
            for arm in self.arms:
                hp = self.final(scope, arm)[0]["hp"]
                out[arm] = ("final", self.missing([j for c in variants(arm, hp) for j in self.final(scope, arm, c)]))
            return out
        new = [arm for arm in self.arms if f"{scope} {arm}" not in self.selected]
        todo = {arm: self.missing(self.drawn(scope, arm)) for arm in new}
        if any(todo.values()):  # the mean of a fold needs all the arms
            return {arm: ("draws", todo[arm]) if arm in new else ("final", []) for arm in self.arms}
        level = self.fold_means([scope]) if new else {}
        out = {}
        for arm in self.arms:
            if arm in new:
                jobs = self.drawn(scope, arm)
                scores = [
                    -1.0 if self.validation(job) is None else self.validation(job) - level[job["fold"]]
                    for job in jobs
                ]
                top = [int(i) for i in np.argsort(-np.array(scores), kind="stable")[:TOP]]
                folds = [k * self.n_folds // CONFIRMATION for k in range(CONFIRMATION)]
                confirmations = [[self.job(scope, arm, i, f, s) for f, s in zip(folds, SEEDS)] for i in top]
                todo = self.missing([job for jobs in confirmations for job in jobs])
                if todo:
                    out[arm] = ("confirmation", todo)
                    continue
                means = [float(np.mean([self.validation(job) or 0.0 for job in jobs])) for jobs in confirmations]
                best = top[int(np.argmax(means))]
                self.select(scope, arm, best, {"top": top, "validation": means})
            out[arm] = ("final", self.missing(self.final(scope, arm)))
        return out

    def select(self, scope, arm, draw, details):
        settings = self.draws(arm)
        hp = [settings[i][0] for i in draw] if self.known else settings[draw][0]
        self.selected[f"{scope} {arm}"] = {"draw": draw, "hp": hp} | details
        path = self.selected_path(scope)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(f"{path}.{os.getpid()}", "w") as f:
            json.dump({k.split()[1]: v for k, v in self.selected.items() if k.split()[0] == scope}, f, indent=1)
        os.replace(f"{path}.{os.getpid()}", path)

    def needed(self):
        """({(scope, arm): (stage, runs to do)}, {result file: run to do})"""
        state = {(scope, arm): row for scope in self.scopes for arm, row in self.stage(scope).items()}
        return state, {self.path(job): job for _, jobs in state.values() for job in jobs}


_dataset = None


def _init(dataset):
    import data

    global _dataset
    _dataset = data.load(os.path.join(DATA, f"{dataset}.npz"))


def _run(item):
    path, job, n_folds = item
    run(_dataset, job, path, n_folds)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("status", "select", "run", "list", "one"))
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--scopes", nargs="*", choices=SCOPES + KNOWN)
    parser.add_argument("--arms", nargs="*", help="default: all the arms of the study")
    parser.add_argument("--jobs", type=int, default=1, help="run: processes")
    parser.add_argument("--out", help="list: folder of jobs.json and runs.txt")
    parser.add_argument("--path", help="one: the run of --out/jobs.json to do")
    args = parser.parse_args()
    if args.command == "one":
        with open(os.path.join(args.out, "jobs.json")) as f:
            job = json.load(f)[args.path]
        if not os.path.exists(args.path):
            _init(args.dataset)
            run(_dataset, job, args.path, DATASETS[args.dataset]["n_folds"], own=True)
        return
    study = Study(args.study, args.dataset, args.scopes, args.arms)
    state, todo = study.needed()
    if args.command == "run":
        with get_context("spawn").Pool(args.jobs, _init, (args.dataset,)) as pool:
            while todo:
                for path in pool.imap_unordered(_run, [(*item, study.n_folds) for item in todo.items()]):
                    print(path, flush=True)
                state, todo = study.needed()
        return
    if args.command == "list":  # for HTCondor, see condor/
        with open(os.path.join(args.out, "jobs.json"), "w") as f:
            json.dump(todo, f)
        with open(os.path.join(args.out, "runs.txt"), "w") as f:
            f.writelines(f"{path}\n" for path in todo)
    for (scope, arm), (stage, jobs) in state.items() if args.command == "status" else ():
        print(f"{scope:8s} {arm:20s} {f'{stage}, {len(jobs)} runs to go' if jobs or stage != 'final' else 'done'}")
    for (scope, arm), _ in state.items() if args.command == "select" else ():
        print(f"{scope:8s} {arm:20s} {json.dumps(study.selected.get(f'{scope} {arm}'))}")
    print(f"{len(todo)} runs in this stage", file=sys.stderr)


if __name__ == "__main__":
    main()
