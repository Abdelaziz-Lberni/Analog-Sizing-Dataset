"""Step 2 - create the train / validation / test / eval splits for every seed.

split types
    random   : rows assigned at random (as in most prior work)
    grouped  : whole anchors (groups) assigned to one side, so perturbation siblings of a test
               design never appear in training. For the OpAmp every design is
               its own group, so 'grouped' == 'random' in distribution.

For each seed the test set is drawn with that seed (so seed variance includes split variance).
'eval' is a fixed random subset of the test set (default 500 designs) that is SPICE-simulated
for every model - all models of a seed are evaluated on the same targets (paired comparison).

Usage:
    python s02_make_splits.py --seeds 0 1 2 3 4 --test-frac 0.10 --n-eval 500
"""
import argparse
import json

import numpy as np

from common import load_dataset, splits_path


def group_split(groups, frac, rng):
    """Return a boolean mask selecting ~frac of the rows by whole groups."""
    ug = np.unique(groups)
    rng.shuffle(ug)
    sizes = {g: c for g, c in zip(*np.unique(groups, return_counts=True))}
    target, chosen, n = frac * len(groups), [], 0
    for g in ug:
        if n >= target:
            break
        chosen.append(g)
        n += sizes[g]
    return np.isin(groups, chosen)


def make(groups, kind, seed, test_frac, val_frac, n_eval):
    rng = np.random.default_rng(1000 + seed)
    n = len(groups)
    g = groups if kind == "grouped" else np.arange(n)
    test = group_split(g, test_frac, rng)
    rest = np.where(~test)[0]
    val_mask = group_split(g[rest], val_frac, rng)
    val, train = rest[val_mask], rest[~val_mask]
    test_idx = np.where(test)[0]
    eval_idx = np.sort(rng.choice(test_idx, size=min(n_eval, len(test_idx)), replace=False))
    return {"train": train.tolist(), "val": val.tolist(), "test": test_idx.tolist(), "eval": eval_idx.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", choices=["miller", "opamp", "both"], default="both")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--test-frac", type=float, default=0.10)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--n-eval", type=int, default=500, help="test designs simulated per model and seed")
    a = ap.parse_args()
    for c in (["miller", "opamp"] if a.circuit == "both" else [a.circuit]):
        ds = load_dataset(c)
        out = {"meta": vars(a)}
        for kind in ("random", "grouped"):
            out[kind] = {}
            for s in a.seeds:
                sp = make(ds["group"], kind, s, a.test_frac, a.val_frac, a.n_eval)
                # sanity: grouped split must not share groups between train and test
                if kind == "grouped":
                    shared = np.intersect1d(ds["group"][sp["train"]], ds["group"][sp["test"]])
                    assert len(shared) == 0, "group leakage in grouped split"
                out[kind][str(s)] = sp
                print(f"[{c}] {kind:7s} seed {s}: train {len(sp['train'])}  val {len(sp['val'])}  "
                      f"test {len(sp['test'])}  eval {len(sp['eval'])}")
        with open(splits_path(c), "w") as f:
            json.dump(out, f)


if __name__ == "__main__":
    main()
