"""Step 9 - histogram of the normalized distance d of the symmetrical OpAmp (paper Fig. 4).

Uses the re-simulated OpAmp data (data/opamp_resim_norm.csv), the same validity filter and the same
8-term distance as s01_build_datasets.py, and marks the cut-off that keeps the 27,000 designs with
the lowest d.

    python s09_distance_hist.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CODE_ROOT, DATA_DIR

SCALE = np.array([10, 1e7, 10, 1e2, 1e2, 1e-3, 1e-3, 1e-3])   # Gain, UGBW, PM, CMRR, PSRR, t_s, P, V_os
BEST_N = 27000
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    n = np.loadtxt(os.path.join(DATA_DIR, "opamp_resim_norm.csv"), delimiter=",")
    valid = (n[:, 5] != 0) & (n[:, 6] != 0) & (n[:, 1] != 0) & (n[:, 1] > 0) & (n[:, 2] > 0) & (n[:, 6] > 0)
    v = n[valid]
    d = np.sqrt(((v / SCALE) ** 2).sum(1))
    order = np.argsort(d)
    cut = d[order[BEST_N - 1]]
    kept, drop = d[order[:BEST_N]], d[order[BEST_N:]]
    print(f"valid {len(v)} of {len(n)}; kept {len(kept)}, discarded {len(drop)}; cut-off d = {cut:.2f}")
    print(f"median |Vos| kept {np.median(abs(v[order[:BEST_N], 7])) * 1e3:.2f} mV, "
          f"discarded {np.median(abs(v[order[BEST_N:], 7])) * 1e3:.2f} mV")

    bins = np.logspace(np.log10(d.min()), np.log10(d.max()), 80)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(kept, bins=bins, color="#3b6ea8", label=f"kept ({len(kept):,})")
    ax.hist(drop, bins=bins, color="#d1495b", label=f"discarded ({len(drop):,})")
    ax.axvline(cut, color="k", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("normalized distance $d$ (Eq. 2)")
    ax.set_ylabel("number of designs")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3, which="major")
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "rev_distance_hist.pdf")
    fig.savefig(out)
    print("written", out)


if __name__ == "__main__":
    main()
