import os
import ast
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

def check_dataset_symmetry(csv_path):
    print(f"\nChecking symmetry in: {csv_path}")
    if not os.path.exists(csv_path):
        print("  -> File not found!")
        return

    m1_m2_w_mismatch = 0
    m1_m2_l_mismatch = 0
    m3_m4_w_mismatch = 0
    m3_m4_l_mismatch = 0
    total_samples = 0

    with open(csv_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # Handle array format "[...]" if present
            if line.startswith('[') and line.endswith(']'):
                try:
                    vals = [float(x) for x in ast.literal_eval(line)]
                except:
                    continue
            else:
                try:
                    vals = [float(x) for x in line.split(',') if x.strip()]
                except:
                    continue
            
            if len(vals) != 14:
                continue
            
            total_samples += 1
            w1, w2, w3, w4, w6, w7, l1, l2, l3, l4, l6, l7, cc, ib = vals
            
            # Use small tolerance for float comparison
            tol = 1e-15
            if abs(w1 - w2) > tol: m1_m2_w_mismatch += 1
            if abs(l1 - l2) > tol: m1_m2_l_mismatch += 1
            if abs(w3 - w4) > tol: m3_m4_w_mismatch += 1
            if abs(l3 - l4) > tol: m3_m4_l_mismatch += 1

    if total_samples == 0:
        print("  -> No valid 14-parameter samples found.")
        return

    print(f"  Total samples checked: {total_samples}")
    print(f"  M1/M2 Width  (w1 == w2) Mismatch: {m1_m2_w_mismatch} / {total_samples} ({(m1_m2_w_mismatch/total_samples)*100:.2f}%)")
    print(f"  M1/M2 Length (l1 == l2) Mismatch: {m1_m2_l_mismatch} / {total_samples} ({(m1_m2_l_mismatch/total_samples)*100:.2f}%)")
    print(f"  M3/M4 Width  (w3 == w4) Mismatch: {m3_m4_w_mismatch} / {total_samples} ({(m3_m4_w_mismatch/total_samples)*100:.2f}%)")
    print(f"  M3/M4 Length (l3 == l4) Mismatch: {m3_m4_l_mismatch} / {total_samples} ({(m3_m4_l_mismatch/total_samples)*100:.2f}%)")
    
    if m1_m2_w_mismatch == 0 and m1_m2_l_mismatch == 0 and m3_m4_w_mismatch == 0 and m3_m4_l_mismatch == 0:
        print("  ✅ SUCCESS: The dataset PERFECTLY respects the symmetry constraints for M1/M2 and M3/M4.")
    else:
        print("  ❌ WARNING: Symmetry constraints are VIOLATED in this dataset.")

if __name__ == "__main__":
    check_dataset_symmetry(os.path.join(PROJECT_DIR, "csv", "params_dataset.csv"))
    check_dataset_symmetry(os.path.join(PROJECT_DIR, "csv_test", "params_dataset.csv"))
