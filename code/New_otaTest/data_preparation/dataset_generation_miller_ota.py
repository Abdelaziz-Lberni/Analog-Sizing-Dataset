import random
import os
import shutil
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

# Load and deduplicate input designs
dff = pd.read_csv(os.path.join(SCRIPT_DIR, "input_data_miller_ota.csv"))
df = dff.drop_duplicates()

# All 14 design parameters to vary ±10%
columns_to_extend = ['w1', 'w2', 'w3', 'w4', 'w6', 'w7', 'l1', 'l2', 'l3', 'l4', 'l6', 'l7', 'cc', 'ib']

# Model bin constraints from nmos1.scs / pmos1.scs
L_COLS = ['l1', 'l2', 'l3', 'l4', 'l6', 'l7']
W_COLS = ['w1', 'w2', 'w3', 'w4', 'w6', 'w7']
L_MIN, W_MIN = 0.18e-6, 0.4e-6

# Generate variations for each row
new_data = []
for _, row in df.iterrows():
    for _ in range(15):
        new_row = row.copy()
        for col in columns_to_extend:
            base_value = row[col]
            if base_value != 0:
                new_value = random.uniform(base_value * 0.95, base_value * 1.05)
                if col in L_COLS:
                    new_value = max(new_value, L_MIN)
                elif col in W_COLS:
                    new_value = max(new_value, W_MIN)
            else:
                new_value = 0
            new_row[col] = new_value
            
        # Enforce symmetry constraints for M1/M2 and M3/M4
        new_row['w2'] = new_row['w1']
        new_row['l2'] = new_row['l1']
        new_row['w4'] = new_row['w3']
        new_row['l4'] = new_row['l3']
        
        new_data.append(new_row)

df_extended = pd.DataFrame(new_data)
df_extended.to_csv(os.path.join(PROJECT_DIR, "data_extended_miller.csv"), index=False)

# Reload for consistent types
df = pd.read_csv(os.path.join(PROJECT_DIR, "data_extended_miller.csv"))


def format_value(val):
    return f"{float(val):.4e}"


def _stage_models():
    """Copy model files to /tmp/ota_models/ to avoid ngspice's spaces-in-path bug."""
    src = os.path.join(PROJECT_DIR, "tech_models", "simple_mos")
    dst = "/tmp/ota_models"
    os.makedirs(dst, exist_ok=True)
    for fname in ("simple_mos.lib", "nmos1.scs", "pmos1.scs"):
        shutil.copy2(os.path.join(src, fname), os.path.join(dst, fname))
    return os.path.join(dst, "simple_mos.lib")


def _stage_src_symlink():
    """Create /tmp/ota_src -> PROJECT_DIR/src to avoid ngspice wrdata spaces-in-path bug."""
    link = "/tmp/ota_src"
    target = os.path.join(PROJECT_DIR, "src")
    if os.path.islink(link):
        os.unlink(link)
    os.symlink(target, link)
    return link


def generate_spfile():
    cir_dir = os.path.join(PROJECT_DIR, "cir_file")
    src_dir = os.path.join(PROJECT_DIR, "src")
    tech_model = _stage_models()
    src_link = _stage_src_symlink()

    # (template, input folder, sp prefix, {placeholder: (folder, subfolder)})
    configs = [
        ("ota_acdc.sp",  "acdc",      "ota_acdc",  {"ac":    ("acdc",      "acdc"),
                                                     "dc":    ("acdc",      "bp"  )}),
        ("ota_phase.sp", "phase",     "ota_phase", {"phase": ("phase",     "pm"  )}),
        ("ota_cmrr.sp",  "cmrr",      "ota_cmrr",  {"cm":    ("cmrr",      "cmrr")}),
        ("ota_psrr.sp",  "psrr",      "ota_psrr",  {"ps":    ("psrr",      "psrr")}),
        
        ("ota_power.sp", "power",     "ota_power", {"power": ("power",     "power")}),
       
    ]

    for i in range(len(df)):
        row = df.iloc[i]

        for cir_file, sp_folder, prefix, output_map in configs:
            with open(os.path.join(cir_dir, cir_file), "r") as f:
                content = f.read()

            # Substitute design parameters
            for col in columns_to_extend:
                content = content.replace("{{" + col + "}}", format_value(row[col]))

            # Substitute tech model path (no spaces via /tmp/ota_models)
            content = content.replace("{{include}}", tech_model)

            # Substitute wrdata output paths (no spaces via /tmp/ota_src symlink)
            for key, (folder, subfolder) in output_map.items():
                out_path = os.path.join(src_link, folder, subfolder, f"{prefix}_{i}")
                content = content.replace("{{" + key + "}}", out_path)

            sp_path = os.path.join(src_dir, sp_folder, "input", f"{prefix}_{i}.sp")
            with open(sp_path, "w") as f:
                f.write(content)

        if (i + 1) % 1000 == 0:
            print(f"Generated {i + 1}/{len(df)} designs")

    print(f"Done. {len(df)} designs x 5 simulation files = {len(df) * 5} .sp files.")


if __name__ == "__main__":
    generate_spfile()
