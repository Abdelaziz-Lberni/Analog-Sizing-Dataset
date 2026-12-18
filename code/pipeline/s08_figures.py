"""Step 8 - figures of the paper, written to the figures/ folder next to this script:

  rev_parity_<circuit>.pdf : SPICE-simulated value vs target, one panel per spec, all models
                             (replaces the per-test-ID scatter plots, old Figs. 11 and 13)
  rev_ecdf.pdf             : ECDF of the relative error per spec, pooled over seeds
  rev_loss_<circuit>.pdf   : training/validation loss curves (seed 0)

The paper includes these files automatically when they exist (\\IfFileExists).

Usage:
    python s08_figures.py --split-miller grouped --split-opamp random --seed 0
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from common import CODE_ROOT, RUNS_DIR, SPEC_NAMES, load_csv, load_dataset, load_splits, rel_err_paper

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)
MODELS = ["gan", "lstm", "kan", "kan_add", "mlp", "nn1"]
NAMES = {"gan": "WGAN-GP", "lstm": "LSTM-based", "kan": "KAN", "kan_add": "Add.-branch ens.",
         "mlp": "MLP", "nn1": "1-NN"}
UNITS = ["dB", "Hz", "deg", "dB", "dB", "W"]
LOG = {1, 5}


def load_runs(circuit, split, seeds):
    ds, sp = load_dataset(circuit), load_splits(circuit)[split]
    out = {}
    for m in MODELS:
        for s in seeds:
            f = os.path.join(RUNS_DIR, circuit, split, f"s{s}", m, "sim_specs.csv")
            if os.path.exists(f):
                out.setdefault(m, []).append((load_csv(f), ds["specs"][np.array(sp[str(s)]["eval"])]))
    return out


def parity(circuit, split, seed):
    """Parity plots at final print size (MDPI full width, 18.46 cm) so that all text stays legible.

    One row per model, one column per specification; shared axis range per column (0.5-99.5 percentile of
    targets and predictions); points outside the range are drawn on the frame as open markers.
    """
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter, NullLocator
    runs = load_runs(circuit, split, [seed])
    models = [m for m in MODELS if m in runs]
    if not models:
        return
    scale = [1, 1e-6, 1, 1, 1, 1e6]            # UGBW in MHz, power in uW
    units = ["dB", "MHz", "deg", "dB", "dB", "\u00b5W"]
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "xtick.minor.size": 0, "ytick.minor.size": 0,
                         "pdf.fonttype": 42})
    W = 18.46 / 2.54
    fig, axes = plt.subplots(len(models), 6, figsize=(W, 1.04 * len(models) + 0.5), squeeze=False)
    data = {m: (runs[m][0][1] * scale, runs[m][0][0] * scale) for m in models}   # (target, simulated)
    for k in range(6):
        vals = np.concatenate([np.concatenate([t[:, k], y[:, k]]) for t, y in data.values()])
        vals = vals[np.isfinite(vals) & ((vals > 0) if k in LOG else True)]
        lo, hi = np.percentile(vals, [0.5, 99.5])
        if k in LOG:
            lo, hi = lo / 1.15, hi * 1.15
        else:
            pad = 0.06 * (hi - lo)
            lo, hi = lo - pad, hi + pad
        for r, m in enumerate(models):
            ax = axes[r, k]
            x, y = data[m][0][:, k], data[m][1][:, k]
            ok = np.isfinite(y) & ((y > 0) if k in LOG else np.ones_like(y, bool))
            xi, yi = np.clip(x[ok], lo, hi), np.clip(y[ok], lo, hi)
            inside = (x[ok] >= lo) & (x[ok] <= hi) & (y[ok] >= lo) & (y[ok] <= hi)
            ax.scatter(xi[inside], yi[inside], s=2.0, alpha=0.45, lw=0, color="#257de0", rasterized=True)
            ax.scatter(xi[~inside], yi[~inside], s=6, facecolors="none", edgecolors="#257de0", lw=0.5,
                       rasterized=True)
            g = np.geomspace(lo, hi, 50) if k in LOG else np.linspace(lo, hi, 50)
            ax.plot(g, g, "k-", lw=0.6)
            ax.plot(g, 0.9 * g, "k--", lw=0.45)
            ax.plot(g, 1.1 * g, "k--", lw=0.45)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            if k in LOG:
                ax.set_xscale("log")
                ax.set_yscale("log")
                for a in (ax.xaxis, ax.yaxis):
                    a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=4))
                    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                    a.set_minor_locator(NullLocator())
                    a.set_minor_formatter(NullFormatter())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(3))
                ax.yaxis.set_major_locator(MaxNLocator(3))
            r2 = 1 - np.sum((y[ok] - x[ok]) ** 2) / np.sum((x[ok] - x[ok].mean()) ** 2)
            rho = spearmanr(x[ok], y[ok]).statistic
            ax.text(0.04, 0.96, f"$R^2$={r2:.2f}\n$\\rho$={rho:.2f}", transform=ax.transAxes, va="top",
                    fontsize=6, linespacing=1.15,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
            ax.set_box_aspect(1)
            if r == 0:
                ax.set_title(f"{SPEC_NAMES[k]} ({units[k]})", pad=3)
            if k == 0:
                ax.set_ylabel(NAMES[m], labelpad=2)
            if r != len(models) - 1:
                ax.tick_params(labelbottom=False)
    fig.supxlabel("Target specification", fontsize=7.5, y=0.005)
    fig.supylabel("SPICE-simulated performance", fontsize=7.5, x=0.003)
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.065, top=0.955, wspace=0.42, hspace=0.10)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"rev_parity_{circuit}.{ext}"), dpi=600)
    plt.close(fig)
    plt.rcdefaults()


def ecdf(splits, seeds):
    fig, axes = plt.subplots(2, 6, figsize=(18, 6), squeeze=False)
    for r, (circuit, split) in enumerate(splits.items()):
        runs = load_runs(circuit, split, seeds)
        for m in [m for m in MODELS if m in runs]:
            e = np.concatenate([rel_err_paper(s, t) for s, t in runs[m]])
            for k in range(6):
                v = np.sort(np.clip(e[:, k], 1e-4, None))
                axes[r, k].plot(v, np.arange(1, len(v) + 1) / len(v), label=NAMES[m])
        for k in range(6):
            ax = axes[r, k]
            ax.set_xscale("log")
            ax.set_xlim(1e-3, 1)
            ax.axvline(0.1, color="k", ls=":", lw=0.6)
            ax.set_title(f"{circuit}: {SPEC_NAMES[k]}", fontsize=9)
            ax.set_xlabel("relative error")
        axes[r, 0].set_ylabel("fraction of targets")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "rev_ecdf.pdf"))
    plt.close(fig)


def losses(circuit, split, seed):
    hs = {}
    for m in MODELS[:-1]:
        f = os.path.join(RUNS_DIR, circuit, split, f"s{seed}", m, "history.json")
        if os.path.exists(f):
            hs[m] = json.load(open(f))
    if not hs:
        return
    fig, axes = plt.subplots(1, len(hs), figsize=(4 * len(hs), 3), squeeze=False)
    for ax, (m, h) in zip(axes[0], hs.items()):
        if m == "gan":
            ax.plot(h["gen_loss"], label="generator")
            ax.plot(h["critic_loss"], label="critic")
            ax.plot(h["l1"], label="L1")
        else:
            ax.plot(h["loss"], label="train")
            ax.plot(h["val_loss"], label="validation")
            ax.set_yscale("log")
        ax.set_title(NAMES[m])
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"rev_loss_{circuit}.pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-miller", default="grouped")
    ap.add_argument("--split-opamp", default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--fig-dir", default=None, help="output folder (default: the paper's figures/)")
    ap.add_argument("--only", choices=["parity", "all"], default="all")
    a = ap.parse_args()
    global FIG_DIR
    if a.fig_dir:
        FIG_DIR = a.fig_dir
    os.makedirs(FIG_DIR, exist_ok=True)
    splits = {"miller": a.split_miller, "opamp": a.split_opamp}
    for c, s in splits.items():
        parity(c, s, a.seed)
        if a.only == "all":
            losses(c, s, a.seed)
    if a.only == "all":
        ecdf(splits, a.seeds)
    print("figures written to", FIG_DIR, sorted(os.path.basename(f) for f in glob.glob(os.path.join(FIG_DIR, "rev_*"))))


if __name__ == "__main__":
    main()
