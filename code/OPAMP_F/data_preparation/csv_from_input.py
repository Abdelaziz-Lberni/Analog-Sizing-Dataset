"""
Generate csv/norm_dataset.csv and csv/params_dataset.csv directly from
input_data_sym_opamp.csv, bypassing ngspice simulations.

norm columns order  : gain, ugbw, pm, cmrr, psrr, tset, power, offset_sys
                      (matches the order expected by generate_datasets.py)
params columns order: ibia, wn1, wn2, wn3, wn4, ln4, wn6, wp8, wp9, wp11, wp12, lp12
                      (values in µm / µA — micro units)

Run after this script:
    python3 data_preparation/generate_datasets.py
"""

import csv
import os

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
CSV_DIR = os.path.join(PROJECT_DIR, "csv")

VDD = 1.2  # supply voltage for power calculation

PARAM_COLS = ["ibia", "wn1", "wn2", "wn3", "wn4", "ln4", "wn6", "wp8", "wp9", "wp11", "wp12", "lp12"]

# norm column order must match what generate_datasets.py / pipeline.py expects:
# [0] ADC/gain, [1] BW/ugbw, [2] PM, [3] CMRR, [4] PSRR,
# [5] settling_time, [6] power, [7] offset
NORM_COLS = ["gain", "ugbw", "pm", "cmrr", "psrr", "tset", "power", "offset_sys"]


def main():
    src = os.path.join(SCRIPT_DIR, "input_data_sym_opamp.csv")
    df = pd.read_csv(src)

    # Derive power from supply current: P = I_VDD * VDD
    df["power"] = df["ibias_perf"] * VDD

    # Drop rows with NaN in any relevant column
    relevant = PARAM_COLS + NORM_COLS
    before = len(df)
    df = df.dropna(subset=relevant)
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped} rows with NaN values. Remaining: {len(df)}")

    os.makedirs(CSV_DIR, exist_ok=True)

    # --- norm_dataset.csv ---
    norm_path = os.path.join(CSV_DIR, "norm_dataset.csv")
    df[NORM_COLS].to_csv(norm_path, index=False, header=False)
    print(f"Generated: {norm_path}  ({len(df)} rows)")

    # --- params_dataset.csv (with header, raw µm/µA values) ---
    params_path = os.path.join(CSV_DIR, "params_dataset.csv")
    df[PARAM_COLS].to_csv(params_path, index=False, header=True)
    print(f"Generated: {params_path}  ({len(df)} rows)")

    print("\nNow run:  python3 data_preparation/generate_datasets.py")


if __name__ == "__main__":
    main()
