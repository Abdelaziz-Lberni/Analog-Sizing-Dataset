import ast
import csv
import math
import os
import shutil
import subprocess

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)          # New_ota/
CIR_DIR     = os.path.join(PROJECT_DIR, "cir_file")
CHECK_DIR   = os.path.join(PROJECT_DIR, "check")
TECH_SRC    = os.path.join(PROJECT_DIR, "tech_models", "simple_mos")
TECH_DST    = "/tmp/ota_models"
TMP_DIR     = "/tmp/ota_reverse"
VDD         = 1.8
VCM         = 0.9

# 14 design-parameter columns (same order as params_dataset.csv)
PARAM_KEYS = ["w1", "w2", "w3", "w4", "w6", "w7",
              "l1", "l2", "l3", "l4", "l6", "l7",
              "cc", "ib"]


def _parse_params_row(row):
    if len(row) == 1:
        s = row[0].strip().strip('"').strip("'")
        if s.startswith(('[', '(')):
            return [float(x) for x in ast.literal_eval(s)]
    return [float(x) for x in row]


def _stage_models():
    """Copy tech model to /tmp to avoid ngspice spaces-in-path bug."""
    os.makedirs(TECH_DST, exist_ok=True)
    for fname in ("simple_mos.lib", "nmos1.scs", "pmos1.scs"):
        src = os.path.join(TECH_SRC, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(TECH_DST, fname))
    return os.path.join(TECH_DST, "simple_mos.lib")


def tmpsp_generation(params_list):
    """Substitute 14 params into each SPICE template and write to /tmp/ota_reverse/input/."""
    tech_lib = _stage_models()

    if len(params_list) == 10:
        w1, w3, w6, w7, l1, l3, l6, l7, cc, ib = [float(v) for v in params_list]
        w2 = w1
        w4 = w3
        l2 = l1
        l4 = l3
        params_list = [w1, w2, w3, w4, w6, w7, l1, l2, l3, l4, l6, l7, cc, ib]
    elif len(params_list) == 14:
        # ENFORCE SYMMETRY for the Differential Pair and Current Mirror if it was a 14-parameter array
        params_list[1] = params_list[0]  # w2 = w1
        params_list[7] = params_list[6]  # l2 = l1
        params_list[3] = params_list[2]  # w4 = w3
        params_list[9] = params_list[8]  # l4 = l3

    w1, w2, w3, w4, w6, w7, l1, l2, l3, l4, l6, l7, cc, ib = [float(v) for v in params_list]
    param_vals = dict(zip(PARAM_KEYS, [w1, w2, w3, w4, w6, w7, l1, l2, l3, l4, l6, l7, cc, ib]))

    tmp_in  = os.path.join(TMP_DIR, "input")
    tmp_out = os.path.join(TMP_DIR, "output")
    os.makedirs(tmp_in,  exist_ok=True)
    os.makedirs(tmp_out, exist_ok=True)

    # (template file, {placeholder: output data path})
    configs = [
        ("ota_acdc.sp",  {"ac":     os.path.join(tmp_out, "ota_acdc"),
                           "dc":    os.path.join(tmp_out, "ota_bp")}),
        ("ota_phase.sp", {"phase":  os.path.join(tmp_out, "ota_phase")}),
        ("ota_cmrr.sp",  {"cm":     os.path.join(tmp_out, "ota_cmrr")}),
        ("ota_psrr.sp",  {"ps":     os.path.join(tmp_out, "ota_psrr")}),
        
        ("ota_power.sp", {"power":  os.path.join(tmp_out, "ota_power")}),
        
    ]

    sp_files = []
    for cir_name, out_map in configs:
        cir_path = os.path.join(CIR_DIR, cir_name)
        if not os.path.exists(cir_path):
            print(f"Warning: template not found: {cir_path}")
            continue
        with open(cir_path) as f:
            content = f.read()

        # Substitute design parameters
        for key, val in param_vals.items():
            content = content.replace("{{" + key + "}}", f"{val:.4e}")

        # Substitute tech model include path
        content = content.replace("{{include}}", tech_lib)

        # Substitute wrdata output paths
        for key, path in out_map.items():
            content = content.replace("{{" + key + "}}", path)

        sp_out = os.path.join(tmp_in, cir_name.replace(".sp", "_tmp.sp"))
        with open(sp_out, "w") as f:
            f.write(content)
        sp_files.append(sp_out)

    return sp_files


def tmplog_generation(sp_files):
    """Run ngspice in batch mode on each temporary SPICE file."""
    log_dir = os.path.join(TMP_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    for sp in sp_files:
        log = os.path.join(log_dir, os.path.basename(sp).replace(".sp", ".log"))
        subprocess.run(["ngspice", "-b", "-o", log, sp], capture_output=True)


def _read_ac(path):
    """Read ngspice wrdata AC file → list of (freq, real, imag)."""
    rows = []
    try:
        with open(path) as f:
            for line in f:
                parts = line.split()
                if not parts or parts[0] == "frequency":
                    continue
                try:
                    rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
                except (ValueError, IndexError):
                    continue
    except FileNotFoundError:
        pass
    return rows


def _read_tran(path):
    """Read ngspice wrdata transient file → list of (time, value)."""
    rows = []
    try:
        with open(path) as f:
            for line in f:
                parts = line.split()
                if not parts or parts[0] == "time":
                    continue
                try:
                    rows.append((float(parts[0]), float(parts[1])))
                except (ValueError, IndexError):
                    continue
    except FileNotFoundError:
        pass
    return rows


def _read_dc(path):
    """Read ngspice wrdata DC file → first numeric second-column value."""
    try:
        with open(path) as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                if parts[0][0].isdigit() or parts[0][0] in '-+':
                    try:
                        return float(parts[1])
                    except (ValueError, IndexError):
                        continue
    except FileNotFoundError:
        pass
    return None


def get_tmpnorm(params_list):
    """Run SPICE for one design and return 6 specs.

    Output order matches norm_dataset.csv:
        gain_db, ugbw, pm, cmrr, psrr , power
    """
    sp_files = tmpsp_generation(params_list)
    tmplog_generation(sp_files)

    tmp_out = os.path.join(TMP_DIR, "output")

    # --- Gain (dB) and UGBW ---
    gain_db = ugbw = 0.0
    ac_rows = _read_ac(os.path.join(tmp_out, "ota_acdc"))
    if ac_rows:
        _, r0, i0 = ac_rows[0]
        gain_db = 20 * math.log10(math.sqrt(r0**2 + i0**2) + 1e-30)
        freqs  = [r[0] for r in ac_rows]
        gains  = [20 * math.log10(math.sqrt(r[1]**2 + r[2]**2) + 1e-30) for r in ac_rows]
        for k in range(len(gains) - 1):
            if gains[k] >= 0 and gains[k+1] < 0:
                f0, f1, g0, g1 = freqs[k], freqs[k+1], gains[k], gains[k+1]
                ugbw = f0 + (f1 - f0) * (-g0) / (g1 - g0)
                break
        else:
            ugbw = freqs[-1] if freqs else 0.0

    # --- Phase Margin ---
    pm = 0.0
    ph_rows = _read_ac(os.path.join(tmp_out, "ota_phase"))
    if ph_rows and ugbw > 0:
        freqs_ph = [r[0] for r in ph_rows]
        for k in range(len(freqs_ph) - 1):
            if freqs_ph[k] <= ugbw <= freqs_ph[k+1]:
                t   = (ugbw - freqs_ph[k]) / (freqs_ph[k+1] - freqs_ph[k] + 1e-30)
                ph0 = math.degrees(math.atan2(ph_rows[k][2],   ph_rows[k][1]))
                ph1 = math.degrees(math.atan2(ph_rows[k+1][2], ph_rows[k+1][1]))
                pm  = 180.0 - abs(ph0 + t * (ph1 - ph0))
                break
        else:
            ph = math.degrees(math.atan2(ph_rows[-1][2], ph_rows[-1][1]))
            pm = 180.0 - abs(ph)

    # --- CMRR ---
    cmrr = 0.0
    cm_rows = _read_ac(os.path.join(tmp_out, "ota_cmrr"))
    if cm_rows:
        _, r, i = cm_rows[0]
        acm_db = 20 * math.log10(math.sqrt(r**2 + i**2) + 1e-30)
        cmrr   = gain_db - acm_db

    # --- PSRR ---
    psrr = 0.0
    ps_rows = _read_ac(os.path.join(tmp_out, "ota_psrr"))
    if ps_rows:
        _, r, i = ps_rows[0]
        aps_db = 20 * math.log10(math.sqrt(r**2 + i**2) + 1e-30)
        psrr   = gain_db - aps_db



    # --- Power ---
    power = 0.0
    pwr = _read_dc(os.path.join(tmp_out, "ota_power"))
    if pwr is not None:
        power = abs(pwr) * VDD



    # Order matches norm_dataset.csv: gain, ugbw, pm, cmrr, psrr,  power
    return gain_db, ugbw, pm, cmrr, psrr, power


def _count_rows(path):
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def _run_reverse_check(input_csv, output_csv, label=""):
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    total = _count_rows(input_csv)
    print(f"[{label}] Reverse check: {total} samples → {output_csv}")
    with open(input_csv) as fin, open(output_csv, "w", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        for i, row in enumerate(reader, 1):
            if not any(v.strip() for v in row):
                continue
            result = get_tmpnorm(_parse_params_row(row))
            writer.writerow(list(result))
            fout.flush()
            if i % 10 == 0 or i == total:
                print(f"  [{label}] {i}/{total} ({100*i/total:.1f}%)")
    print(f"[{label}] Done.")
    # Mirror to csv_plot/ for acc_cal_no_offset.py
    csv_plot_dir = os.path.join(PROJECT_DIR, "csv_plot")
    os.makedirs(csv_plot_dir, exist_ok=True)
    shutil.copy2(output_csv, os.path.join(csv_plot_dir, os.path.basename(output_csv)))


def reverse_check_1(input_csv=None, output_csv=None):
    """Reverse check on RNN predictions."""
    input_csv  = input_csv  or os.path.join(CHECK_DIR, "RNN_tst", "params_rnn.csv")
    output_csv = output_csv or os.path.join(CHECK_DIR, "RNN_tst", "norm_out_rnn.csv")
    _run_reverse_check(input_csv, output_csv, label="RNN")


def reverse_check_2(input_csv=None, output_csv=None):
    """Reverse check on GAN predictions."""
    input_csv  = input_csv  or os.path.join(CHECK_DIR, "GAN_tst", "params_gan.csv")
    output_csv = output_csv or os.path.join(CHECK_DIR, "GAN_tst", "norm_out_gan.csv")
    _run_reverse_check(input_csv, output_csv, label="GAN")


def reverse_check_3(input_csv=None, output_csv=None):
    """Reverse check on KAN predictions."""
    input_csv  = input_csv  or os.path.join(CHECK_DIR, "KAN_tst", "params_kan.csv")
    output_csv = output_csv or os.path.join(CHECK_DIR, "KAN_tst", "norm_out_kan.csv")
    _run_reverse_check(input_csv, output_csv, label="KAN")


def reverse_check_4(input_csv=None, output_csv=None):
    """Reverse check on MLP predictions."""
    input_csv  = input_csv  or os.path.join(CHECK_DIR, "MLP_tst", "params_mlp.csv")
    output_csv = output_csv or os.path.join(CHECK_DIR, "MLP_tst", "norm_out_mlp.csv")
    _run_reverse_check(input_csv, output_csv, label="MLP")


if __name__ == "__main__":
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    '''if cmd in ("gan", "all"):
        reverse_check_2()
    if cmd in ("rnn", "all"):
        reverse_check_1()'''
    if cmd in ("kan", "all"):
        reverse_check_3()
    if cmd in ("mlp", "all"):
        reverse_check_4()
