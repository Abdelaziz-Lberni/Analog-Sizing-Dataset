"""Step 7 - simulation-in-the-loop optimisation baseline (differential evolution at a given budget).

Differential evolution (a GA-family optimiser; rand/1/bin, pop 20, F 0.7, CR 0.9) searches the
log-scaled parameter box spanned by the training designs, minimising the one-sided spec violation
(0 = all six specs met). Every candidate is simulated with the same ngspice netlists as the models.
For each target and budget B (number of SPICE runs) we record whether a design meeting all six specs
within tolerance was found, so the curve can be compared with the learned models, which use ONE
simulation per target (or k for WGAN best-of-k) after paying the dataset cost once.

Usage:
    python s07_optimizer_baseline.py --circuit opamp --n-targets 50 --budget 1000 --workers 12
"""
import argparse
import json
import os

import numpy as np

from common import (CIRCUITS, RESULTS_DIR, free_to_full, load_dataset, load_splits, meets_one_sided,
                    one_sided_violation)

BUDGETS = [20, 50, 100, 200, 500, 1000, 2000]
TOLS = [0.05, 0.10, 0.20]


def de_search(circuit, target, lo, hi, budget, seed, pop=20, F=0.7, CR=0.9):
    """Returns array of simulated specs for every evaluation (len == budget)."""
    from spice import simulate
    rng = np.random.default_rng(seed)
    dim = len(lo)
    to_params = lambda u: free_to_full(circuit, np.exp(lo + u * (hi - lo))[None, :])[0]
    X = rng.random((pop, dim))
    specs, fit = [], np.empty(pop)
    for i in range(pop):
        s = simulate(circuit, to_params(X[i]))
        specs.append(s)
        fit[i] = one_sided_violation(s, target)[0]
    while len(specs) < budget:
        for i in range(pop):
            if len(specs) >= budget:
                break
            a, b, c = X[rng.choice([j for j in range(pop) if j != i], 3, replace=False)]
            mutant = np.clip(a + F * (b - c), 0, 1)
            cross = rng.random(dim) < CR
            cross[rng.integers(dim)] = True
            trial = np.where(cross, mutant, X[i])
            s = simulate(circuit, to_params(trial))
            specs.append(s)
            f = one_sided_violation(s, target)[0]
            if f <= fit[i]:
                X[i], fit[i] = trial, f
    return np.array(specs)


def _job(args):
    circuit, k, target, lo, hi, budget = args
    return k, de_search(circuit, target, lo, hi, budget, seed=k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", required=True, choices=list(CIRCUITS))
    ap.add_argument("--split", default="random")
    ap.add_argument("--seed", default="0", help="which split seed provides the targets")
    ap.add_argument("--n-targets", type=int, default=50)
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()

    ds, sp = load_dataset(a.circuit), load_splits(a.circuit)[a.split][a.seed]
    free = CIRCUITS[a.circuit]["free_idx"]
    tr = np.array(sp["train"])
    P = np.log(np.abs(ds["params"][tr][:, free]) + 1e-30)
    lo, hi = P.min(0), P.max(0)
    ev = np.array(sp["eval"])[: a.n_targets]
    targets = ds["specs"][ev]

    out_npz = os.path.join(RESULTS_DIR, f"optimizer_{a.circuit}_{a.split}_s{a.seed}.npz")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    done = dict(np.load(out_npz, allow_pickle=True)) if os.path.exists(out_npz) else {}
    jobs = [(a.circuit, k, targets[k], lo, hi, a.budget) for k in range(len(ev)) if f"t{k}" not in done]

    from multiprocessing import Pool
    with Pool(a.workers or max(1, os.cpu_count() - 1)) as pool:
        for k, specs in pool.imap_unordered(_job, jobs):
            done[f"t{k}"] = specs
            np.savez_compressed(out_npz, **done)
            print(f"target {k + 1}/{len(ev)} done")

    summary = {"n_targets": len(ev), "budget": a.budget, "pass_rate": {}}
    for tol in TOLS:
        row = {}
        for B in [b for b in BUDGETS if b <= a.budget]:
            ok = [np.any(np.all(meets_one_sided(done[f"t{k}"][:B], np.repeat(targets[k:k + 1], B, 0), tol), 1))
                  for k in range(len(ev))]
            row[B] = float(np.mean(ok) * 100)
        summary["pass_rate"][f"{int(tol * 100)}%"] = row
    # learned models / baselines on exactly the same targets (one simulation per target)
    import glob
    from common import RUNS_DIR, load_csv
    summary["models_same_targets"] = {}
    for d in sorted(glob.glob(os.path.join(RUNS_DIR, a.circuit, a.split, f"s{a.seed}", "*"))):
        f = os.path.join(d, "sim_specs.csv")
        if os.path.exists(f):
            S = load_csv(f)[: len(ev)]
            summary["models_same_targets"][os.path.basename(d)] = {
                f"{int(t * 100)}%": float(np.all(meets_one_sided(S, targets, t), 1).mean() * 100) for t in TOLS}
    js = out_npz.replace(".npz", ".json")
    json.dump(summary, open(js, "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
