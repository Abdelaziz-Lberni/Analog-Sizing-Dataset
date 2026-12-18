"""Step 4 - SPICE-verify every prediction file that has not been simulated yet.

For each runs/.../pred_params*.csv without a matching sim_specs*.csv, simulate all rows with
the original ngspice netlists (via spice.py) and write sim_specs*.csv (same row order).
Interrupted runs resume from the .partial file.

Usage:
    python s04_simulate.py                       # everything pending
    python s04_simulate.py --circuit opamp --workers 12
    python s04_simulate.py --circuit miller --split grouped --model gan
"""
import argparse
import glob
import os

from common import RUNS_DIR, load_csv, save_csv
from spice import simulate_many


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", default="*")
    ap.add_argument("--split", default="*")
    ap.add_argument("--seed", default="*")
    ap.add_argument("--model", default="*")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    seed = a.seed if a.seed == "*" else f"s{a.seed}"
    pattern = os.path.join(RUNS_DIR, a.circuit, a.split, seed, a.model, "pred_params*.csv")
    files = sorted(glob.glob(pattern))
    pending = [f for f in files if not os.path.exists(f.replace("pred_params", "sim_specs"))]
    print(f"{len(files)} prediction files, {len(pending)} to simulate")
    for f in pending:
        circuit = os.path.relpath(f, RUNS_DIR).split(os.sep)[0]
        P = load_csv(f)
        print(f"[{circuit}] {os.path.relpath(f, RUNS_DIR)}  ({len(P)} designs)")
        out = f.replace("pred_params", "sim_specs")
        S = simulate_many(circuit, P, a.workers, partial_path=out + ".partial")
        save_csv(out, S)
        os.remove(out + ".partial")


if __name__ == "__main__":
    main()
