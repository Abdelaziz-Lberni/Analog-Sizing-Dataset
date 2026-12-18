"""Step 10 - illustration of anchor-based local sampling (paper Fig. 3, design_space_exploration.pdf).

Redraws the original illustration with the perturbation actually used by
New_otaTest/data_preparation/dataset_generation_miller_ota.py: each free parameter of an anchor is
multiplied by a factor drawn uniformly from [0.95, 1.05] (+-5 %). The original figure's legend said +-10 %.
Schematic two-dimensional view with synthetic anchors.

    python s10_design_space_fig.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CODE_ROOT

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)
PERT = 0.05            # +-5 % multiplicative perturbation
N_PER_ANCHOR = 25

# anchor positions of the original illustration (normalized parameter space)
ANCHORS = np.array([
    [0.12, 0.87], [0.15, 0.79], [0.40, 0.86], [0.47, 0.73], [0.58, 0.67], [0.69, 0.58],
    [0.26, 0.51], [0.34, 0.52], [0.33, 0.39], [0.45, 0.33], [0.59, 0.21], [0.57, 0.14],
    [0.22, 0.22], [0.25, 0.25], [0.77, 0.27],
])


def main(fig_dir=FIG_DIR):
    rng = np.random.default_rng(0)
    pts = np.concatenate([a * rng.uniform(1 - PERT, 1 + PERT, size=(N_PER_ANCHOR, 2)) for a in ANCHORS])

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.scatter(pts[:, 0], pts[:, 1], s=14, color="#9ccfe0", alpha=0.85,
               label=r"Perturbed samples ($\pm$5% per parameter)")
    ax.scatter(ANCHORS[:, 0], ANCHORS[:, 1], s=55, marker="^", color="#0b1f8a",
               label=r"Anchors ($N_\mathrm{base}$)")
    ax.annotate("Macroscopic\ncoverage", xy=(0.72, 0.62), xytext=(0.88, 0.84), ha="center",
                arrowprops=dict(arrowstyle="->", color="0.3"))
    ax.annotate("Dense local\nneighborhoods", xy=(0.22, 0.17), xytext=(0.05, 0.08), ha="center",
                arrowprops=dict(arrowstyle="->", color="0.3"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"Normalized parameter 1 ($W^{(1)}$)")
    ax.set_ylabel(r"Normalized parameter 2 ($W^{(2)}$)")
    ax.grid(alpha=0.3, ls="--")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    fig.tight_layout()
    out = os.path.join(fig_dir, "design_space_exploration.pdf")
    fig.savefig(out)
    print("written", out)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else FIG_DIR)
