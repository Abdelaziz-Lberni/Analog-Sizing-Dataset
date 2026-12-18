"""Step 1 - rebuild clean, ALIGNED datasets with design IDs and anchor (group) IDs.

Miller OTA
    The original export (get_data0.py) wrote one spec row per design ID with a .out file
    (18,960) but skipped the 43 IDs whose .sp netlist is missing when writing params
    (18,917 rows). generate_datasets.py then zip()-ed both files, so from ID 12948 on every
    spec row was paired with the parameters of a later design (31.6 % of rows).
    Here every row is built from ONE design ID: specs from csv/norm_dataset.csv (row k is the
    k-th ID in sorted order, exactly as written by get_data0.py) and parameters parsed from
    that same ID's .sp file. IDs without a .sp file are dropped.
    Anchor (group) ID = design_id // 15  (15 consecutive perturbations per unique anchor,
    see dataset_generation_miller_ota.py); this is verified below.

Symmetrical OpAmp
    csv/norm_dataset.csv and csv/params_dataset_parsed.csv come from the same source table
    (csv_from_input.py) and are aligned. Each grid design is its own group.

The cleaning rules of generate_datasets.py are reproduced (and counted) so that results are
comparable with the paper; use --pm-min / --best-n to change them.

Usage:
    python s01_build_datasets.py                 # both circuits
    python s01_build_datasets.py --circuit miller
"""
import argparse
import csv
import json
import math
import os
import re

import numpy as np

from common import CIRCUITS, DATA_DIR, dataset_path

PER_ANCHOR = 15


def miller_distance(s):  # formula used by New_otaTest/data_preparation/generate_datasets.py
    return math.sqrt((s[0] / 10) ** 2 + (s[1] / 1e6) ** 2 + (s[2] / 10) ** 2
                     + (s[3] / 1e2) ** 2 + (s[4] / 1e2) ** 2 + (s[5] / 1e-4) ** 2)


def opamp_distance(n8):  # formula used by OPAMP_F/data_preparation/generate_datasets.py (8 columns)
    return math.sqrt((n8[0] / 10) ** 2 + (n8[1] / 1e7) ** 2 + (n8[2] / 10) ** 2 + (n8[3] / 1e2) ** 2
                     + (n8[4] / 1e2) ** 2 + (n8[5] / 1e-3) ** 2 + (n8[6] / 1e-3) ** 2 + (n8[7] / 1e-3) ** 2)


def _float_or_nan(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def build_miller(pm_min, counts):
    proj = CIRCUITS["miller"]["project"]
    acdc = os.path.join(proj, "src", "acdc", "acdc")
    sp_dir = os.path.join(proj, "src", "acdc", "input")
    ids = sorted({re.search(r"_(\d+)\.out$", f).group(1) for f in os.listdir(acdc) if f.endswith(".out")}, key=int)
    norm_rows = [r for r in csv.reader(open(os.path.join(proj, "csv", "norm_dataset.csv"))) if r]
    if len(norm_rows) != len(ids):
        raise SystemExit(f"norm_dataset.csv has {len(norm_rows)} rows but {len(ids)} .out IDs: "
                         "the CSV is not from the current src/ folder - re-run get_data0.py first.")
    counts["simulated_designs"] = len(ids)

    keys = {f"param_{k}": k for k in CIRCUITS["miller"]["param_names"] if k not in ("cc", "ib")}
    keys.update({"cc": "cc", "ibias": "ib"})
    specs, params, dids, dropped = [], [], [], {"missing_sp": 0, "nan": 0, "zero": 0, "negative": 0, "pm": 0}
    for did, nr in zip(ids, norm_rows):
        sp = os.path.join(sp_dir, f"ota_acdc_{did}.sp")
        if not os.path.exists(sp):
            dropped["missing_sp"] += 1
            continue
        vals = {}
        for line in open(sp):
            m = re.match(r"\.param\s+(\S+)=(\S+)", line.strip())
            if m and m.group(1) in keys:
                vals[keys[m.group(1)]] = _float_or_nan(m.group(2))
        p = [vals.get(k, float("nan")) for k in CIRCUITS["miller"]["param_names"]]
        s = [_float_or_nan(x) for x in nr]
        if any(x != x for x in s + p):
            dropped["nan"] += 1
            continue
        if s[1] == 0 or s[5] == 0:
            dropped["zero"] += 1
            continue
        if s[1] < 0 or s[2] < 0 or s[5] < 0:
            dropped["negative"] += 1
            continue
        if s[2] <= pm_min:
            dropped["pm"] += 1
            continue
        specs.append(s)
        params.append(p)
        dids.append(int(did))
    counts["dropped"] = dropped
    specs, params, dids = np.array(specs), np.array(params), np.array(dids)
    group = dids // PER_ANCHOR

    # verify the anchor structure: siblings of one anchor are within +-5 % of the anchor, so any two
    # siblings differ by at most a factor 1.05/0.95 = 1.105 (lengths/widths clipped at the minimum are fine)
    worst = 0.0
    for g in np.unique(group):
        p = params[group == g]
        if len(p) > 1:
            worst = max(worst, float(np.max(p.max(0) / p.min(0))))
    counts["max_within_anchor_ratio"] = worst
    if worst > 1.12:
        print(f"WARNING: within-anchor parameter ratio {worst:.3f} > 1.105 - check the id//15 grouping")
    d = np.array([miller_distance(s) for s in specs])
    return specs, params, dids, group, d


def build_opamp(best_n, counts, resim=False):
    proj = CIRCUITS["opamp"]["project"]
    norm_file = (os.path.join(DATA_DIR, "opamp_resim_norm.csv") if resim
                 else os.path.join(proj, "csv", "norm_dataset.csv"))
    if resim and not os.path.exists(norm_file):
        raise SystemExit("data/opamp_resim_norm.csv not found: run  python s00_check_dataset.py --circuit opamp --full")
    counts["spec_source"] = "re-simulated with the evaluation netlist (s00 --full)" if resim else "input_data_sym_opamp.csv"
    norm = [r for r in csv.reader(open(norm_file)) if r]
    par = [r for r in csv.reader(open(os.path.join(proj, "csv", "params_dataset_parsed.csv"))) if r]
    if len(norm) != len(par):
        raise SystemExit(f"OpAmp norm ({len(norm)}) and params ({len(par)}) row counts differ")
    counts["source_designs"] = len(norm)
    dropped = {"nan": 0, "zero": 0, "negative": 0, "best_n": 0}
    rows = []
    for i, (nr, pr) in enumerate(zip(norm, par)):
        n8 = [_float_or_nan(x) for x in nr]
        p = [_float_or_nan(x) for x in pr]
        if any(x != x for x in n8 + p):
            dropped["nan"] += 1
            continue
        if n8[5] == 0 or n8[6] == 0 or n8[1] == 0:
            dropped["zero"] += 1
            continue
        if n8[1] < 0 or n8[2] < 0 or n8[6] < 0:
            dropped["negative"] += 1
            continue
        rows.append((opamp_distance(n8), i, n8, p))
    rows.sort(key=lambda r: r[0])
    if best_n and len(rows) > best_n:
        dropped["best_n"] = len(rows) - best_n
        rows = rows[:best_n]
    counts["dropped"] = dropped
    d = np.array([r[0] for r in rows])
    dids = np.array([r[1] for r in rows])
    full = np.array([r[2] for r in rows])
    specs = full[:, [0, 1, 2, 3, 4, 6]]
    params = np.array([r[3] for r in rows])
    counts["offset_and_tset_kept_in_npz"] = True
    return specs, params, dids, dids.copy(), d, full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", choices=["miller", "opamp", "both"], default="both")
    ap.add_argument("--pm-min", type=float, default=30.0, help="Miller: drop PM <= this (original: 30)")
    ap.add_argument("--best-n", type=int, default=27000, help="OpAmp: keep the N lowest-d designs (0 = keep all)")
    ap.add_argument("--opamp-resim", action="store_true",
                    help="OpAmp: use specs re-simulated by s00_check_dataset.py --full instead of the source table")
    a = ap.parse_args()
    os.makedirs(DATA_DIR, exist_ok=True)
    for c in (["miller", "opamp"] if a.circuit == "both" else [a.circuit]):
        counts = {}
        if c == "miller":
            specs, params, dids, group, d = build_miller(a.pm_min, counts)
            extra = {}
        else:
            specs, params, dids, group, d, full = build_opamp(a.best_n, counts, a.opamp_resim)
            extra = {"specs_full8": full}
        counts.update(final=len(specs), n_groups=int(len(np.unique(group))))
        np.savez_compressed(dataset_path(c), specs=specs, params=params, design_id=dids, group=group, d=d, **extra)
        with open(os.path.join(DATA_DIR, f"{c}_counts.json"), "w") as f:
            json.dump(counts, f, indent=2)
        print(f"[{c}] {json.dumps(counts)}")


if __name__ == "__main__":
    main()
