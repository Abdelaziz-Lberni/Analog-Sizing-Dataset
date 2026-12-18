"""Step 5 - learning-free baselines (no SPICE needed: they return existing, already simulated designs).

  nn1    : 1-nearest-neighbour lookup - for each target, the training design whose specs are
           closest (min-max normalised spec space); its SPICE specs are its dataset row.
  random : a random training design per target ("null hypothesis"); 20 draws are
           stored as pred/sim _k<j> files so the evaluation can average them.

Both are valid only because s01 rebuilt the Miller dataset with aligned spec/parameter rows.

Usage:
    python s05_baselines.py
"""
import argparse
import json
import os

import numpy as np
from scipy.spatial import cKDTree

from common import MinMax, load_dataset, load_splits, run_dir, save_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", choices=["miller", "opamp", "both"], default="both")
    ap.add_argument("--random-draws", type=int, default=20)
    a = ap.parse_args()
    for c in (["miller", "opamp"] if a.circuit == "both" else [a.circuit]):
        ds = load_dataset(c)
        splits = load_splits(c)
        for split in ("random", "grouped"):
            for seed, sp in splits[split].items():
                tr, ev = np.array(sp["train"]), np.array(sp["eval"])
                sc = MinMax(ds["specs"][tr])
                _, j = cKDTree(sc.fwd(ds["specs"][tr])).query(sc.fwd(ds["specs"][ev]), k=1)
                out = run_dir(c, split, seed, "nn1")
                save_csv(os.path.join(out, "pred_params.csv"), ds["params"][tr[j]])
                save_csv(os.path.join(out, "sim_specs.csv"), ds["specs"][tr[j]])
                json.dump({"model": "nn1", "no_spice": True}, open(os.path.join(out, "meta.json"), "w"))

                rng = np.random.default_rng(int(seed))
                out = run_dir(c, split, seed, "random")
                for k in range(a.random_draws):
                    pick = tr[rng.integers(0, len(tr), len(ev))]
                    suf = "" if k == 0 else f"_k{k}"
                    save_csv(os.path.join(out, f"pred_params{suf}.csv"), ds["params"][pick])
                    save_csv(os.path.join(out, f"sim_specs{suf}.csv"), ds["specs"][pick])
                json.dump({"model": "random", "no_spice": True, "draws": a.random_draws},
                          open(os.path.join(out, "meta.json"), "w"))
            print(f"[{c}] {split}: baselines written for seeds {list(splits[split])}")


if __name__ == "__main__":
    main()
