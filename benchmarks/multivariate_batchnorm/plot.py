"""
Figures and table of the synthetic validation, from results/ (see run.py and timing.py).

Usage: python plot.py [--out figs]
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator, ScalarFormatter
from run import ALPHA, BETA, RESULTS


GEOMETRIES = ("AI", "LE", "SKL")
METHODS = ("SCAL", "DIAG", "LW", "ADA", "SQRT")
# names in the note: the "adaptive" mode is ADA_0, and "sqrt" has the same errors as "adaptive_running" (ADA)
LABELS = {
    "SCAL": "scalar",
    "DIAG": "diagonal",
    "LW": "LW",
    "ADA": r"ADA$_0$",
    "SQRT": "ADA = SQRT",
}
STYLE = {
    "SCAL": {"color": "#b8741a", "ls": (0, (4, 1, 1, 1)), "marker": "^", "ms": 2.5},
    "DIAG": {"color": "#2a9d8f", "ls": "-.", "marker": "s", "ms": 2},
    "LW": {"color": "#8c8c8c", "ls": ":", "marker": "."},
    "ADA": {"color": "#d1495b", "ls": "--", "marker": "."},
    "SQRT": {"color": "#1f5fa8", "ls": "-", "marker": "o", "mfc": "white"},
}
KS = {6: (4, 8, 16, 22, 32, 64), 16: (32, 137, 256)}
PHASES = {"train": "training", "inf": "inference"}
# with the common warm-up, ADA and SQRT have the same running statistics: in inference, only LW and SQRT are shown
SHOWN = {"train": METHODS, "inf": ("SCAL", "DIAG", "LW", "SQRT")}
AT = 2000  # batch at which the errors are reported
plt.rcParams.update(
    {
        "font.size": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 2.5,
    }
)


def load(prefix=""):
    """mean over seeds: res[(geometry, p, K, kappa, shift, alpha, beta)][key] = array over the recorded batches.
    The main grid and the baselines (prefix "diag_") are merged, the alpha grid is loaded with prefix "alpha_"."""
    runs = defaultdict(list)
    for path in glob.glob(os.path.join(RESULTS, f"{prefix}*_seed*.json")):
        fields = os.path.basename(path)[:-5].split("_")
        tag = fields.pop(0) if len(fields) == 9 else ""
        if prefix == "" and tag not in ("", "diag"):
            continue
        g, p, K, kappa, shift, alpha, beta, seed = fields
        config = (
            g,
            int(p[1:]),
            int(K[1:]),
            int(kappa[5:]),
            float(shift[5:]),
            float(alpha[5:]),
            float(beta[4:]),
        )
        with open(path) as f:
            runs[config, tag].append(json.load(f))
    res = defaultdict(dict)
    for (config, _tag), outs in runs.items():
        res[config].update(
            {
                k: np.mean([o[k] for o in outs], axis=0)
                for k in outs[0]
                if k != "batches"
            }
        )
        res[config]["batches"] = np.array(outs[0]["batches"])
    if prefix == "":
        gap = max(
            np.abs(r["inf|ADA"] - r["inf|SQRT"]).max()
            for r in res.values()
            if "inf|ADA" in r
        )
        print(f"max inference gap between ADA and SQRT: {gap:.1e}")
    return res


def geometry_gap(res):
    """largest relative gap of LE and SKL to AI at batch 2000, over the batch sizes and methods"""
    return max(
        abs(
            at(res[(g, p, K, 100, 0.0, ALPHA, BETA)], f"{ph}|{m}")
            / at(res[("AI", p, K, 100, 0.0, ALPHA, BETA)], f"{ph}|{m}")
            - 1
        )
        for g in ("LE", "SKL")
        for p in KS
        for K in KS[p]
        for ph in PHASES
        for m in SHOWN[ph]
    )


def at(r, key):
    return r[key][list(r["batches"]).index(AT)]


def log_axes(ax, ticks):
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xticks(ticks), ax.xaxis.set_major_formatter(ScalarFormatter())
    (
        ax.xaxis.set_minor_locator(NullLocator()),
        ax.yaxis.set_minor_formatter(NullFormatter()),
    )
    ax.tick_params(labelsize=6.5)


def legend(fig, methods=METHODS):
    handles = [plt.Line2D([], [], **STYLE[m], label=LABELS[m]) for m in methods]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(methods),
        fontsize=8,
        handlelength=3,
    )


def fig_batch_size(res, out):
    """e against K at batch 2000: rows geometries, columns (d, phase)"""
    fig, axs = plt.subplots(3, 4, figsize=(6.2, 4.6), sharey="row")
    for i, g in enumerate(GEOMETRIES):
        for j, (p, phase) in enumerate((p, ph) for p in KS for ph in PHASES):
            ax, Ks, d = axs[i, j], KS[p], p * (p + 1) // 2
            for m in SHOWN[phase]:
                ax.plot(
                    Ks,
                    [
                        at(res[(g, p, K, 100, 0.0, ALPHA, BETA)], f"{phase}|{m}")
                        for K in Ks
                    ],
                    **STYLE[m],
                )
            ax.axvline(d + 1, color="k", lw=0.5, ls=":")
            log_axes(ax, Ks)
            if i == 0:
                ax.set_title(f"$d={d}$, {PHASES[phase]}")
            if i == 2:
                ax.set_xlabel("$K$")
            if j == 0:
                ax.set_ylabel(f"{g}\n$e$")
    legend(fig)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(out, "fig-sqrt-K.pdf"))


def fig_batch_size_means(res, out):
    """e against K at batch 2000 with batch-dependent means, d = 21: rows phases, columns geometries"""
    fig, axs = plt.subplots(2, 3, figsize=(6.2, 3.4), sharey=True)
    Ks = KS[6]
    for i, phase in enumerate(PHASES):
        for j, g in enumerate(GEOMETRIES):
            ax = axs[i, j]
            for m in SHOWN[phase]:
                ax.plot(
                    Ks,
                    [
                        at(res[(g, 6, K, 100, 0.05, ALPHA, BETA)], f"{phase}|{m}")
                        for K in Ks
                    ],
                    **STYLE[m],
                )
            ax.axvline(22, color="k", lw=0.5, ls=":")
            log_axes(ax, Ks)
            if i == 0:
                ax.set_title(g)
            if i == 1:
                ax.set_xlabel("$K$")
            if j == 0:
                ax.set_ylabel(f"{PHASES[phase]}\n$e$")
    legend(fig)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(out, "fig-sqrt-K-means.pdf"))


def fig_batches(res, out):
    """training error of ADA_0 and ADA (SQRT) against the batch index: rows d, columns geometries, one color per K"""
    fig, axs = plt.subplots(2, 3, figsize=(6.2, 3.9), sharex=True, sharey="row")
    Ks = {6: (4, 16, 64), 16: (32, 137, 256)}
    for i, p in enumerate(Ks):
        colors = plt.cm.Blues(np.linspace(0.4, 1.0, 3))
        for j, g in enumerate(GEOMETRIES):
            ax = axs[i, j]
            for K, color in zip(Ks[p], colors):
                r = res[(g, p, K, 100, 0.0, ALPHA, BETA)]
                ax.plot(r["batches"], r["train|SQRT"], color=color, ls="-", lw=1.1)
                ax.plot(r["batches"], r["train|ADA"], color=color, ls="--", lw=1.1)
            ax.set_xscale("log"), ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(labelsize=6.5)
            if i == 0:
                ax.set_title(g)
            if i == 1:
                ax.set_xlabel("batch $b$")
            if j == 0:
                ax.set_ylabel(f"$d={p * (p + 1) // 2}$\n$e$")
        handles = [
            plt.Line2D([], [], color=c, lw=1.5, label=f"$K={K}$")
            for K, c in zip(Ks[p], colors)
        ]
        axs[i, 2].legend(
            handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=6.5
        )
    styles = [
        plt.Line2D([], [], color="k", ls=ls, label=LABELS[m])
        for m, ls in (("SQRT", "-"), ("ADA", "--"))
    ]
    fig.legend(handles=styles, loc="lower center", ncol=2, fontsize=8, handlelength=3)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(out, "fig-sqrt-batches.pdf"))


def fig_alpha(res, out):
    """training error at the last batch against alpha: rows scenarios, columns geometries, one color per K"""
    fig, axs = plt.subplots(2, 3, figsize=(6.2, 3.6), sharex=True, sharey="row")
    alphas = sorted({c[5] for c in res})
    Ks = (4, 16, 64)
    colors = plt.cm.Blues(np.linspace(0.4, 1.0, 3))
    for i, (shift, title) in enumerate(((0.0, "base"), (0.05, "batch means"))):
        for j, g in enumerate(GEOMETRIES):
            ax = axs[i, j]
            for K, color in zip(Ks, colors):
                rs = [res[(g, 6, K, 100, shift, a, BETA)] for a in alphas]
                ax.plot(
                    alphas,
                    [r["train|ADA_run"][-1] for r in rs],
                    color=color,
                    ls="-",
                    marker="o",
                    mfc="white",
                )
                ax.plot(
                    alphas,
                    [r["train|ADA"][-1] for r in rs],
                    color=color,
                    ls="--",
                    marker=".",
                )
            ax.axvline(BETA, color="k", lw=0.5, ls=":")
            log_axes(ax, alphas)
            ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            if i == 0:
                ax.set_title(g)
            if i == 1:
                ax.set_xlabel(r"$\alpha$")
            if j == 0:
                ax.set_ylabel(f"{title}\n$e$")
    handles = [
        plt.Line2D([], [], color=c, lw=1.5, label=f"$K={K}$")
        for K, c in zip(Ks, colors)
    ]
    handles += [
        plt.Line2D([], [], color="k", ls=ls, label=LABELS[m])
        for m, ls in (("SQRT", "-"), ("ADA", "--"))
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, handlelength=3)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(out, "fig-alpha.pdf"))


def table_scenarios(res, out):
    """d = 21, K = 16: base, ill-conditioned C*, batch-dependent means"""
    rows = []
    for g in GEOMETRIES:
        for label, (kappa, shift) in (
            ("base", (100, 0.0)),
            ("$\\kappa=10^4$", (10_000, 0.0)),
            ("batch means", (100, 0.05)),
        ):
            r = res[(g, 6, 16, kappa, shift, ALPHA, BETA)]
            cells = []
            for phase in PHASES:
                v = [at(r, f"{phase}|{m}") for m in SHOWN[phase]]
                cells += [
                    f"$\\mathbf{{{x:.3f}}}$" if x == min(v) else f"${x:.3f}$" for x in v
                ]
            rows.append(f"{g} & {label} & " + " & ".join(cells) + "\\\\")
        rows.append("\\midrule")
    with open(os.path.join(out, "tab-sqrt-scenarios.tex"), "w") as f:
        f.write("\n".join(rows[:-1]) + "\n")


def table_timing(out, dtype="float32"):
    """CPU time in ms, from timing.py, for K - 1 < d"""
    path = os.path.join(RESULTS, "timing.json")
    with open(path) as f:
        rows = [r for r in json.load(f) if r["dtype"] == dtype and r["K"] - 1 < r["d"]]
    keys = ("layer|LW", "layer|ADA", "layer|ADA_run", "layer|SQRT")
    lines = [
        f"{r['d']} & {r['K']} & " + " & ".join(f"${r[k]:.1f}$" for k in keys) + "\\\\"
        for r in rows
    ]
    with open(os.path.join(out, "tab-timing.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="figs")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = load()
    print(f"largest relative gap of LE and SKL to AI: {geometry_gap(res):.1%}")
    fig_batch_size(res, args.out)
    fig_batch_size_means(res, args.out)
    fig_batches(res, args.out)
    table_scenarios(res, args.out)
    table_timing(args.out)
    if glob.glob(os.path.join(RESULTS, "alpha_*")):
        fig_alpha(load("alpha_"), args.out)
