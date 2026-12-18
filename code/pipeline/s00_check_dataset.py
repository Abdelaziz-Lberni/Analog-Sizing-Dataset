"""Step 0 - check that the stored dataset specifications are reproduced by the evaluation netlists.

The models' predictions are evaluated with testing/reverse_check.py. The comparison with the
targets is only valid if the dataset itself was produced with the same netlist and model.
For the symmetrical OpAmp this is not documented: its specs come precomputed in
data_preparation/input_data_sym_opamp.csv (csv_from_input.py: "bypassing ngspice simulations").

  check : re-simulate a random sample of dataset designs and compare with the stored values.
          The Miller OTA (simulated in this project) is checked the same way as a control:
          it should agree almost exactly, which validates the check itself.
  --full: re-simulate the WHOLE OpAmp source table (27,999 designs, all 8 outputs) and write
          data/opamp_resim_norm.csv; then run  s01_build_datasets.py --opamp-resim  so that the
          dataset, the targets and the evaluation all use the same netlist and model.

Usage (Linux machine with ngspice):
    python s00_check_dataset.py --n 200                 # both circuits, sample check
    python s00_check_dataset.py --circuit opamp --full  # only if the check fails
Output: results/dataset_check.md (+ .json)
"""
import argparse
import csv
import json
import os
import re

import numpy as np

from common import CIRCUITS, DATA_DIR, RESULTS_DIR, SPEC_NAMES
from spice import simulate_many

# agreement criteria: median and 95th-percentile relative difference per spec
TOL_MEDIAN, TOL_P95 = 0.01, 0.05


def source_rows(circuit):
    """(params, specs6) of the ORIGINAL source data, aligned (Miller: by design ID)."""
    proj = CIRCUITS[circuit]["project"]
    if circuit == "opamp":
        norm = np.loadtxt(os.path.join(proj, "csv", "norm_dataset.csv"), delimiter=",")
        par = np.loadtxt(os.path.join(proj, "csv", "params_dataset_parsed.csv"), delimiter=",")
        return par, norm[:, [0, 1, 2, 3, 4, 6]], norm
    acdc = os.path.join(proj, "src", "acdc", "acdc")
    sp_dir = os.path.join(proj, "src", "acdc", "input")
    ids = sorted({re.search(r"_(\d+)\.out$", f).group(1) for f in os.listdir(acdc) if f.endswith(".out")}, key=int)
    norm = [r for r in csv.reader(open(os.path.join(proj, "csv", "norm_dataset.csv"))) if r]
    keys = {f"param_{k}": k for k in CIRCUITS["miller"]["param_names"] if k not in ("cc", "ib")}
    keys.update({"cc": "cc", "ibias": "ib"})
    P, S = [], []
    for did, nr in zip(ids, norm):
        f = os.path.join(sp_dir, f"ota_acdc_{did}.sp")
        if not os.path.exists(f):
            continue
        vals = dict((keys[m.group(1)], float(m.group(2))) for m in
                    (re.match(r"\.param\s+(\S+)=(\S+)", l.strip()) for l in open(f)) if m and m.group(1) in keys)
        try:
            s = [float(x) for x in nr]
        except ValueError:
            continue
        P.append([vals[k] for k in CIRCUITS["miller"]["param_names"]])
        S.append(s)
    return np.array(P), np.array(S), None


def check(circuit, n, workers, rng):
    P, S, _ = source_rows(circuit)
    ok = np.all(np.isfinite(S), 1) & (S[:, 1] > 0) & (S[:, 5] > 0)
    idx = rng.choice(np.where(ok)[0], size=min(n, ok.sum()), replace=False)
    sim = simulate_many(circuit, P[idx], workers,
                        partial_path=os.path.join(RESULTS_DIR, f"dataset_check_{circuit}.partial"))
    rel = np.abs(sim - S[idx]) / np.abs(S[idx])
    stats = {"n": int(len(idx)), "failed_sims": int(np.sum(np.all(sim == 0, 1)))}
    for k, name in enumerate(SPEC_NAMES):
        stats[name] = {"median": float(np.median(rel[:, k])), "p95": float(np.percentile(rel[:, k], 95)),
                       "max": float(np.max(rel[:, k]))}
    stats["agrees"] = bool(all(stats[s]["median"] <= TOL_MEDIAN and stats[s]["p95"] <= TOL_P95 for s in SPEC_NAMES))
    np.savetxt(os.path.join(RESULTS_DIR, f"dataset_check_{circuit}.csv"),
               np.hstack([idx[:, None], S[idx], sim]), delimiter=",", fmt="%.8e",
               header="row," + ",".join(f"stored_{s}" for s in SPEC_NAMES) + "," + ",".join(f"sim_{s}" for s in SPEC_NAMES))
    os.remove(os.path.join(RESULTS_DIR, f"dataset_check_{circuit}.partial"))
    return stats


def full_resim(workers):
    P, _, _ = source_rows("opamp")
    out = os.path.join(DATA_DIR, "opamp_resim_norm.csv")
    S = simulate_many("opamp", P, workers, partial_path=out + ".partial", raw=True)
    np.savetxt(out, S, delimiter=",", fmt="%.8e")
    os.remove(out + ".partial")
    print(f"written {out} ({len(S)} designs, {int(np.sum(np.all(S == 0, 1)))} failed). "
          "Next: python s01_build_datasets.py --opamp-resim")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", choices=["miller", "opamp", "both"], default="both")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--full", action="store_true", help="re-simulate the whole OpAmp source table")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if a.full:
        full_resim(a.workers)
        return
    rng = np.random.default_rng(0)
    res = {c: check(c, a.n, a.workers, rng) for c in (["miller", "opamp"] if a.circuit == "both" else [a.circuit])}
    lines = ["# Dataset reproducibility check", "",
             f"Relative difference between stored and re-simulated specs (criterion: median ≤ {TOL_MEDIAN:.0%}, "
             f"95th percentile ≤ {TOL_P95:.0%} for every spec).", "",
             "| Circuit | n | failed | " + " | ".join(f"{s} med / p95" for s in SPEC_NAMES) + " | Verdict |",
             "|---|---|---|" + "---|" * len(SPEC_NAMES) + "---|"]
    for c, s in res.items():
        cells = " | ".join(f"{100 * s[n]['median']:.2f}% / {100 * s[n]['p95']:.2f}%" for n in SPEC_NAMES)
        lines.append(f"| {c} | {s['n']} | {s['failed_sims']} | {cells} | {'AGREES' if s['agrees'] else 'DIFFERS'} |")
    if "opamp" in res and not res["opamp"]["agrees"]:
        lines += ["", "**The OpAmp source data are NOT reproduced by the evaluation netlist.** Run:",
                  "`python s00_check_dataset.py --circuit opamp --full` then `python s01_build_datasets.py --opamp-resim`",
                  "and continue the pipeline from s02 (all OpAmp results must use the re-simulated data)."]
    open(os.path.join(RESULTS_DIR, "dataset_check.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump(res, open(os.path.join(RESULTS_DIR, "dataset_check.json"), "w"), indent=2)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
