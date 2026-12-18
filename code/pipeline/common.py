"""Shared configuration, data loading and metrics for the experiments of the paper.

Nothing in the original project folders is modified: every script reads from
New_otaTest/ or OPAMP_F/ and writes only inside pipeline/.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.path.dirname(HERE)                     # .../codeReview
DATA_DIR = os.path.join(HERE, "data")
RUNS_DIR = os.path.join(HERE, "runs")
RESULTS_DIR = os.path.join(HERE, "results")

SPEC_NAMES = ["Gain", "UGBW", "PM", "CMRR", "PSRR", "Power"]
POWER_COL = 5

MILLER_PARAMS = ["w1", "w2", "w3", "w4", "w6", "w7", "l1", "l2", "l3", "l4", "l6", "l7", "cc", "ib"]
# free parameters actually learned (w2=w1, l2=l1, w4=w3, l4=l3 are tied), same as the original notebooks
MILLER_FREE = [0, 2, 4, 5, 6, 8, 10, 11, 12, 13]

OPAMP_PARAMS = ["ibia", "wn1", "wn2", "wn3", "wn4", "ln4", "wn6", "wp8", "wp9", "wp11", "wp12", "lp12"]

CIRCUITS = {
    "miller": dict(
        project=os.path.join(CODE_ROOT, "New_otaTest"),
        param_names=MILLER_PARAMS,
        free_idx=MILLER_FREE,
        reverse_check=os.path.join(CODE_ROOT, "New_otaTest", "testing", "reverse_check.py"),
        sim_keep=[0, 1, 2, 3, 4, 5],          # reverse_check returns 6 values
    ),
    "opamp": dict(
        project=os.path.join(CODE_ROOT, "OPAMP_F"),
        param_names=OPAMP_PARAMS,
        free_idx=list(range(12)),
        reverse_check=os.path.join(CODE_ROOT, "OPAMP_F", "testing", "reverse_check.py"),
        sim_keep=[0, 1, 2, 3, 4, 6],          # reverse_check returns 8 values (tset at 5, offset at 7)
    ),
}


# --------------------------------------------------------------------------- data
def dataset_path(circuit):
    return os.path.join(DATA_DIR, f"{circuit}_clean.npz")


def load_dataset(circuit):
    """Returns dict with specs (N,6), params (N,P full), group (N,), design_id (N,), d (N,)."""
    z = np.load(dataset_path(circuit))
    return {k: z[k] for k in z.files}


def splits_path(circuit):
    return os.path.join(DATA_DIR, f"{circuit}_splits.json")


def load_splits(circuit):
    with open(splits_path(circuit)) as f:
        return json.load(f)


def free_to_full(circuit, p_free):
    """Map learned (free) parameters back to the full parameter vector."""
    if circuit == "opamp":
        return p_free
    w1, w3, w6, w7, l1, l3, l6, l7, cc, ib = [p_free[:, i] for i in range(10)]
    return np.stack([w1, w1, w3, w3, w6, w7, l1, l1, l3, l3, l6, l7, cc, ib], axis=1)


class MinMax:
    """[-1, 1] min-max scaler fitted on training data only (same as the original notebooks)."""

    def __init__(self, x):
        self.lo = x.min(axis=0, keepdims=True)
        self.rng = x.max(axis=0, keepdims=True) - self.lo + 1e-9

    def fwd(self, x):
        return 2.0 * (x - self.lo) / self.rng - 1.0

    def inv(self, y):
        return (y + 1.0) / 2.0 * self.rng + self.lo


# --------------------------------------------------------------------------- runs
def run_dir(circuit, split, seed, model):
    return os.path.join(RUNS_DIR, circuit, split, f"s{seed}", model)


def save_csv(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savetxt(path, np.asarray(arr, dtype=float), delimiter=",", fmt="%.8e")


def load_csv(path):
    return np.atleast_2d(np.loadtxt(path, delimiter=","))


# --------------------------------------------------------------------------- metrics
def rel_err_paper(pred, target):
    """Per-sample, per-spec relative error exactly as in the paper / acc_cal script:
    |pred-target|/|target|, with power error set to 0 when pred < target.
    The error of each spec is capped at 1 (100 %), i.e. a spec cannot have negative
    coverage. Without the cap a single non-functional design (e.g. no unity-gain crossing, for
    which the simulator returns UGBW = 1e10 Hz) contributes an error of ~1000 and dominates the
    mean over 500 targets."""
    e = np.abs(pred - target) / np.abs(target)
    e[pred[:, POWER_COL] < target[:, POWER_COL], POWER_COL] = 0.0
    e[~np.isfinite(e)] = 1.0
    return np.minimum(e, 1.0)


def non_functional(pred):
    """Designs that do not work as amplifiers: gain <= 0 dB or no unity-gain crossing (UGBW >= 1e9 Hz)."""
    return (pred[:, 0] <= 0) | (pred[:, 1] >= 1e9) | ~np.all(np.isfinite(pred[:, :6]), axis=1)


def meets_one_sided(pred, target, tol):
    """Designer's definition: Gain/UGBW/PM/CMRR/PSRR >= (1-tol)*target and Power <= (1+tol)*target."""
    ok_merit = pred[:, :5] >= (1.0 - tol) * target[:, :5]
    ok_power = pred[:, POWER_COL] <= (1.0 + tol) * target[:, POWER_COL]
    return np.concatenate([ok_merit, ok_power[:, None]], axis=1)


def one_sided_violation(pred, target):
    """Sum of relative one-sided shortfalls (0 = all specs met). Used for best-of-k and GA objective."""
    pred = np.atleast_2d(pred)
    target = np.atleast_2d(target)
    v_merit = np.clip((target[:, :5] - pred[:, :5]) / np.abs(target[:, :5]), 0, None)
    v_power = np.clip((pred[:, POWER_COL] - target[:, POWER_COL]) / np.abs(target[:, POWER_COL]), 0, None)
    v = v_merit.sum(axis=1) + v_power
    v[~np.isfinite(v)] = 1e3
    return v


def summarize(pred, target, tols=(0.05, 0.10, 0.20)):
    e = rel_err_paper(pred, target)
    out = {"coverage": (1 - e.mean(axis=0)).tolist(), "mean_coverage": float(1 - e.mean()),
           "nonfunc": float(non_functional(pred).mean() * 100)}
    for t in tols:
        key = f"{int(round(t * 100))}"
        out[f"within{key}"] = ((e < t).mean(axis=0) * 100).tolist()
        out[f"within{key}_mean"] = float((e < t).mean() * 100)
        out[f"joint2s_{key}"] = float(np.all(e < t, axis=1).mean() * 100)
        out[f"joint1s_{key}"] = float(np.all(meets_one_sided(pred, target, t), axis=1).mean() * 100)
    return out
