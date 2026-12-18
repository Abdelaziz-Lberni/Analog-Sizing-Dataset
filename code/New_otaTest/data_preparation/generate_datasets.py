"""
Generates csv_test/ and csv_train/ folders from the raw csv/ data for Miller OTA.

Pipeline:
  1. Parse csv/params_dataset.csv 
  2. Sort norm_dataset + params_dataset by euclidean distance
  3. Split 99% train / 1% test
  4. Write out csv_train and csv_test datasets
"""

import csv
import os
import numpy as np
from math import sqrt

SPLIT_SEED = 42

# SPICE unit suffixes
UNIT_MAP = {
    't': 1e12, 'g': 1e9, 'meg': 1e6, 'k': 1e3,
    'm': 1e-3, 'u': 1e-6, 'n': 1e-9, 'p': 1e-12, 'f': 1e-15,
}

def parse_spice_value(s):
    """Convert a SPICE value string like '1u', '450n', '6.5e-06' to float."""
    s = str(s).strip().lower()
    for suffix, multiplier in sorted(UNIT_MAP.items(), key=lambda x: -len(x[0])):
        if s.endswith(suffix):
            return float(s[:-len(suffix)]) * multiplier
    return float(s)

def parse_params_file(input_path, output_path):
    """Parse params_dataset.csv, convert SPICE notation to floats."""
    with open(input_path, "r") as infile, open(output_path, "w", newline="") as outfile:
        reader = csv.reader(infile)
        writer = csv.writer(outfile)

        header = next(reader)  # skip header
        for row in reader:
            values = [parse_spice_value(v) for v in row]
            writer.writerow([f"{v:.6e}" for v in values])
    print(f"Generated: {output_path}")

def sort_by_euclidean(norm_path, params_path):
    raw_norm = []
    with open(norm_path, "r") as f:
        for row in csv.reader(f):
            raw_norm.append(row)

    raw_params = []
    with open(params_path, "r") as f:
        for row in csv.reader(f):
            raw_params.append(row)

    # REVISION FIX: zip() silently truncates; mismatched lengths mean misaligned spec/param rows
    if len(raw_norm) != len(raw_params):
        raise SystemExit(f"norm ({len(raw_norm)}) and params ({len(raw_params)}) row counts differ: "
                         "the two CSVs are not aligned - regenerate them with get_data0.py")

    norm_rows = []
    params_rows = []
    dropped_nan = 0
    dropped_zero = 0
    dropped_negative = 0
    dropped_pm = 0

    PM_MIN = 30.0  # minimum acceptable phase margin (degrees)

    for nr, pr in zip(raw_norm, raw_params):
        try:
            nf = [float(x) for x in nr]
            pf = [float(x) for x in pr]

            # NaN check
            if any(x != x for x in nf) or any(x != x for x in pf):
                dropped_nan += 1
                continue

            # norm columns: gain(0), ugbw(1), pm(2), cmrr(3), psrr(4), power(5)
            # Zero check on ugbw(1), power(5)
            if nf[1] == 0.0 or nf[5] == 0.0:
                dropped_zero += 1
                continue

            # Negative check on ugbw(1), pm(2), power(5)
            if nf[1] < 0 or nf[2] < 0 or nf[5] < 0:
                dropped_negative += 1
                continue

            # Phase margin filter: keep only PM > 30°
            if nf[2] <= PM_MIN:
                dropped_pm += 1
                continue

            norm_rows.append(nf)
            params_rows.append(pf)
        except ValueError:
            dropped_nan += 1
            continue

    total_dropped = dropped_nan + dropped_zero + dropped_negative + dropped_pm
    if total_dropped > 0:
        print(f"Data cleaning summary:")
        print(f"  Dropped {dropped_nan} rows with NaN/invalid values")
        print(f"  Dropped {dropped_zero} rows with zero values")
        print(f"  Dropped {dropped_negative} rows with negative values")
        print(f"  Dropped {dropped_pm} rows with PM <= {PM_MIN}°")
        print(f"  Remaining: {len(norm_rows)} rows")

    combined = []
    for norm, params in zip(norm_rows, params_rows):
        euc = sqrt(
            (norm[0] / 10.0) ** 2       # gain
            + (norm[1] / 1e6) ** 2      # ugbw
            + (norm[2] / 10.0) ** 2     # pm
            
            + (norm[3] / 1e2) ** 2      # cmrr
            + (norm[4] / 1e2) ** 2      # psrr
            
            + (norm[5] / 1e-4) ** 2     # power
        )
        combined.append((norm, params, euc))

    combined.sort(key=lambda x: x[2])

    sorted_norm = [c[0] for c in combined]
    sorted_params = [c[1] for c in combined]
    sorted_euc = [c[2] for c in combined]
    return sorted_norm, sorted_params, sorted_euc

def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    print(f"Generated: {path}")

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    csv_dir = os.path.join(project_dir, "csv")
    norm_path = os.path.join(csv_dir, "norm_dataset.csv")
    params_raw_path = os.path.join(csv_dir, "params_dataset.csv")
    params_path = os.path.join(csv_dir, "params_dataset_parsed.csv")

    for p in [norm_path, params_raw_path]:
        if not os.path.exists(p):
            print(f"Missing: {p}")
            print("Run extract_data.py first to generate the raw CSV files.")
            return

    # Parse params
    parse_params_file(params_raw_path, params_path)

    # Sort
    sorted_norm, sorted_params, sorted_euc = sort_by_euclidean(norm_path, params_path)

    # 99/1 train/test split
    n = len(sorted_norm)
    rng = np.random.default_rng(SPLIT_SEED)
    indices = rng.permutation(n).tolist()

    split = int(n * 0.99)
    train_idx = sorted(indices[:split])
    test_idx = indices[split:]

    train_norm = [sorted_norm[i] for i in train_idx]
    train_params = [sorted_params[i] for i in train_idx]
    train_euc = [[sorted_euc[i]] for i in train_idx]

    test_norm = [sorted_norm[i] for i in test_idx]
    test_params = [sorted_params[i] for i in test_idx]

    train_dir = os.path.join(project_dir, "csv_train")
    test_dir = os.path.join(project_dir, "csv_test")

    write_csv(os.path.join(train_dir, "norm_dataset_sorted_eucsqrt.csv"), train_norm)
    write_csv(os.path.join(train_dir, "params_dataset_sorted_eucsqrt.csv"), train_params)
    write_csv(os.path.join(train_dir, "euc_dataset_sorted_eucsqrt.csv"), train_euc)

    write_csv(os.path.join(test_dir, "norm_dataset.csv"), test_norm)
    write_csv(os.path.join(test_dir, "params_dataset.csv"), test_params)

    print(f"\nDone! Train: {len(train_norm)} rows, Test: {len(test_norm)} rows")

if __name__ == "__main__":
    main()
