import ast
import csv
import os
import re
import subprocess
from math import fabs, log10

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)  # project/
CIR_DIR = os.path.join(PROJECT_DIR, "data_preparation", "cir_file")
TMP_DIR = os.path.join(PROJECT_DIR, "tmp")
CHECK_DIR = os.path.join(PROJECT_DIR, "check")


def _parse_params_row(row):
    if len(row) == 1:
        s = row[0].strip().strip('"').strip("'")
        if s.startswith('[') or s.startswith('('):
            return [float(x) for x in ast.literal_eval(s)]
    return [float(x) for x in row]


FIXED_L = {
    1: 1.2, 2: 1.2, 3: 1.2,
    6: 0.7, 7: 0.7,
    8: 1.0,
    9: 1.0, 10: 1.0,
    11: 2.0, 14: 2.0,
}


def _get_transistor_params(params_list):
    ibia, wn1, wn2, wn3, wn4, ln4, wn6, wp8, wp9, wp11, wp12, lp12 = params_list
    mos = {
        1:  (wn1,  FIXED_L[1]),  2:  (wn2,  FIXED_L[2]),  3:  (wn3,  FIXED_L[3]),
        4:  (wn4,  ln4),         5:  (wn4,  ln4),
        6:  (wn6,  FIXED_L[6]),  7:  (wn6,  FIXED_L[7]),
        8:  (wp8,  FIXED_L[8]),
        9:  (wp9,  FIXED_L[9]),  10: (wp9,  FIXED_L[10]),
        11: (wp11, FIXED_L[11]), 14: (wp11, FIXED_L[14]),
        12: (wp12, lp12),        13: (wp12, lp12),
    }
    return mos, ibia


def change_params(params_list, infile, outfile):
    mos_params, ibias_val = _get_transistor_params(params_list)
    for line in infile:
        if line.startswith("m"):
            match = re.match(r'm(\d+)', line)
            if match:
                mos_num = int(match.group(1))
                if mos_num in mos_params:
                    w_val, l_val = mos_params[mos_num]
                    w_val = abs(w_val) * 1e-6
                    l_val = abs(l_val) * 1e-6
                    parts = line.split()
                    parts = [
                        f"w={w_val:.4e}" if p.startswith("w=") else
                        f"l={l_val:.4e}" if p.startswith("l=") else p
                        for p in parts
                    ]
                    line = " ".join(parts) + "\n"
        elif line.startswith("Ibias"):
            parts = line.split()
            parts[-1] = f"{abs(ibias_val) * 1e-6:.4e}"
            line = " ".join(parts) + "\n"
        outfile.write(line)


def tmpsp_generation(params_list):
    input_files = [
        os.path.join(CIR_DIR, "opamp_acdc.sp"),
        os.path.join(CIR_DIR, "opamp_phase.sp"),
        os.path.join(CIR_DIR, "opamp_cmrr.sp"),
        os.path.join(CIR_DIR, "opamp_psrr.sp"),
        os.path.join(CIR_DIR, "opamp_power.sp"),
        os.path.join(CIR_DIR, "opamp_offset.sp"),
        os.path.join(CIR_DIR, "opamp_st.sp"),
    ]
    tmp_input_dir = os.path.join(TMP_DIR, "input")
    output_files = [
        os.path.join(tmp_input_dir, "opamp_bandwidth_tmp.sp"),
        os.path.join(tmp_input_dir, "opamp_phase_tmp.sp"),
        os.path.join(tmp_input_dir, "opamp_CMRR_tmp.sp"),
        os.path.join(tmp_input_dir, "opamp_PSRR_tmp.sp"),
        os.path.join(tmp_input_dir, "opamp_power_tmp.sp"),
        os.path.join(tmp_input_dir, "opamp_offset_tmp.sp"),
        os.path.join(tmp_input_dir, "opamp_st_tmp.sp"),
    ]
    os.makedirs(tmp_input_dir, exist_ok=True)
    for in_f, out_f in zip(input_files, output_files):
        with open(in_f, "r") as fin, open(out_f, "w") as fout:
            change_params(params_list, fin.readlines(), fout)


def tmplog_generation():
    tmp_input_dir = os.path.join(TMP_DIR, "input")
    tmp_output_dir = os.path.join(TMP_DIR, "output")
    os.makedirs(tmp_output_dir, exist_ok=True)
    commands = [
        (os.path.join(tmp_input_dir, "opamp_bandwidth_tmp.sp"), os.path.join(tmp_output_dir, "opamp_bandwidth_tmp.log")),
        (os.path.join(tmp_input_dir, "opamp_phase_tmp.sp"),     os.path.join(tmp_output_dir, "opamp_phase_tmp.log")),
        (os.path.join(tmp_input_dir, "opamp_CMRR_tmp.sp"),      os.path.join(tmp_output_dir, "opamp_CMRR_tmp.log")),
        (os.path.join(tmp_input_dir, "opamp_PSRR_tmp.sp"),      os.path.join(tmp_output_dir, "opamp_PSRR_tmp.log")),
        (os.path.join(tmp_input_dir, "opamp_power_tmp.sp"),     os.path.join(tmp_output_dir, "opamp_power_tmp.log")),
        (os.path.join(tmp_input_dir, "opamp_offset_tmp.sp"),    os.path.join(tmp_output_dir, "opamp_offset_tmp.log")),
        (os.path.join(tmp_input_dir, "opamp_st_tmp.sp"),        os.path.join(tmp_output_dir, "opamp_st_tmp.log")),
    ]
    for sp_file, log_file in commands:
        result = subprocess.run(["ngspice", "-b", "-o", log_file, sp_file], capture_output=True)
        if result.returncode != 0:
            print(f"Warning: ngspice failed for {sp_file}")


def _ADC_GBW():
    path = os.path.join(TMP_DIR, "output", "opamp_bandwidth_tmp.log")
    with open(path, "r") as f:
        lines = f.readlines()
    data = []
    for line in lines:
        parts = line.split()
        if len(parts) < 2: continue
        try: data.append((float(parts[0]), float(parts[1])))
        except ValueError: continue
    if not data: raise ValueError("No numeric data parsed from bandwidth log.")
    ADC = data[0][1]
    phi = data[0][0]
    best_idx, best_abs = 0, abs(data[0][1])
    found_sign_change = False
    for i in range(1, len(data)):
        prev_mag, mag = data[i-1][1], data[i][1]
        if abs(mag) < best_abs: best_abs = abs(mag); best_idx = i
        if (prev_mag >= 0 and mag <= 0) or (prev_mag <= 0 and mag >= 0):
            phi = data[i-1][0] if abs(prev_mag) <= abs(mag) else data[i][0]
            found_sign_change = True; break
    if not found_sign_change: phi = data[best_idx][0]
    return [ADC, phi], phi


def _PM(phi, tol_rel=1e-6):
    path = os.path.join(TMP_DIR, "output", "opamp_phase_tmp.log")
    with open(path, "r") as f: lines = f.readlines()
    best = None
    for line in lines:
        parts = line.split()
        if len(parts) < 2: continue
        try: fval, ph = float(parts[0]), float(parts[1])
        except ValueError: continue
        if fval == phi or abs(fval - phi) <= tol_rel * max(1.0, abs(phi)):
            return 180.0 - fabs(57.29577 * ph)
        diff = abs(fval - phi)
        pm_val = 180.0 - fabs(57.29577 * ph)
        if best is None or diff < best[0]: best = (diff, pm_val, fval)
    return best[1] if best else None


def _CMRR(adc_db):
    path = os.path.join(TMP_DIR, "output", "opamp_CMRR_tmp.log")
    with open(path, "r") as f: lines = f.readlines()
    for line in lines:
        parts = line.split()
        if len(parts) > 2 and parts[0].startswith("1"):
            vm_cmrr = float(parts[1])
            if vm_cmrr > 0: return adc_db - 20.0 * log10(vm_cmrr)
            return None
    return None


def _PSRR(adc_db):
    path = os.path.join(TMP_DIR, "output", "opamp_PSRR_tmp.log")
    with open(path, "r") as f: lines = f.readlines()
    for line in lines:
        parts = line.split()
        if len(parts) > 2 and parts[0].startswith("1"):
            v_psrr = abs(float(parts[1]))
            if v_psrr > 0: return adc_db - 20.0 * log10(v_psrr)
            return None
    return None


def _settling_time():
    path = os.path.join(TMP_DIR, "output", "opamp_st_tmp.log")
    with open(path, "r") as f: lines = f.readlines()
    time_list, value_list = [], []
    for line in lines:
        parts = line.split()
        if not parts: continue
        try:
            if len(parts) >= 3: t, v = float(parts[1]), float(parts[2])
            else: t, v = float(parts[0]), float(parts[1])
        except (ValueError, IndexError): continue
        time_list.append(t); value_list.append(v)
    if not time_list or not value_list: return 0.0
    final_value = value_list[-1]
    tolerance = 0.01 * abs(final_value) if final_value != 0 else 1e-9
    for i in range(len(value_list) - 1, -1, -1):
        if abs(value_list[i] - final_value) > tolerance:
            return time_list[i + 1] if i + 1 < len(time_list) else time_list[i]
    return 0.0


def _power():
    path = os.path.join(TMP_DIR, "output", "opamp_power_tmp.log")
    VDD = 1.2
    with open(path, "r") as f: lines = f.readlines()
    for line in lines:
        lower = line.lower()
        if "i(vdd)" in lower or "i(v.vdd)" in lower or "vdd#branch" in lower:
            for part in line.split():
                try: return abs(float(part)) * VDD
                except ValueError: continue
    return None


def _offset():
    path = os.path.join(TMP_DIR, "output", "opamp_offset_tmp.log")
    with open(path, "r") as f: lines = f.readlines()
    voltages = {}
    for line in lines:
        lower = line.lower().strip()
        for node in ['net6', 'inp']:
            if node in lower:
                for p in reversed(line.split()):
                    try: voltages[node] = float(p); break
                    except ValueError: continue
    if 'net6' in voltages and 'inp' in voltages:
        return voltages['net6'] - voltages['inp']
    return None


def get_tmpnorm(params_list):
    tmpsp_generation(params_list)
    tmplog_generation()
    try:
        store_list, freq = _ADC_GBW()
        ADC, GBW = store_list[0], store_list[1]
    except Exception:
        ADC, GBW, freq = 0.0, 0.0, None
    PM = _PM(freq) if freq is not None else 0.0
    CMRR = _CMRR(ADC) or 0.0
    PSRR = _PSRR(ADC) or 0.0
    ST = _settling_time() or 0.0
    PWR = _power() or 0.0
    OFFSET = _offset() or 0.0
    return ADC, GBW, PM, CMRR, PSRR, ST, PWR, OFFSET


def _count_rows(path):
    with open(path, "r") as f:
        return sum(1 for line in f if line.strip())


def _run_reverse_check(input_csv, output_csv, label=""):
    total = _count_rows(input_csv)
    print(f"[{label}] Starting reverse check: {total} samples from {input_csv}")
    with open(input_csv, "r") as fin, open(output_csv, "w", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        for i, row in enumerate(reader, 1):
            params_list = _parse_params_row(row)
            result = get_tmpnorm(params_list)
            writer.writerow(list(result))
            fout.flush()
            if i % 10 == 0 or i == total:
                print(f"  [{label}] {i}/{total} done ({100*i/total:.1f}%)")
    print(f"[{label}] Finished. Output: {output_csv}")
    # Mirror to csv_plot/ so acc_cal_no_offset.py always sees fresh data
    import shutil
    csv_plot_dir = os.path.join(PROJECT_DIR, "csv_plot")
    os.makedirs(csv_plot_dir, exist_ok=True)
    shutil.copy2(output_csv, os.path.join(csv_plot_dir, os.path.basename(output_csv)))


def reverse_check_1(input_csv=None, output_csv=None):
    if input_csv is None:
        input_csv = os.path.join(CHECK_DIR, "RNN_tst", "params_rnn.csv")
    if output_csv is None:
        output_csv = os.path.join(CHECK_DIR, "RNN_tst", "norm_out_rnn.csv")
    _run_reverse_check(input_csv, output_csv, label="RNN")


def reverse_check_2(input_csv=None, output_csv=None):
    if input_csv is None:
        input_csv = os.path.join(CHECK_DIR, "GAN_tst", "params_gan.csv")
    if output_csv is None:
        output_csv = os.path.join(CHECK_DIR, "GAN_tst", "norm_out_gan.csv")
    _run_reverse_check(input_csv, output_csv, label="GAN")





def reverse_check_3(input_csv=None, output_csv=None):
    if input_csv is None:
        input_csv = os.path.join(CHECK_DIR, "KAN_tst", "params_kan.csv")
    if output_csv is None:
        output_csv = os.path.join(CHECK_DIR, "KAN_tst", "norm_out_kan.csv")
    _run_reverse_check(input_csv, output_csv, label="KAN")


def reverse_check_pykan(input_csv=None, output_csv=None):
    if input_csv is None:
        input_csv = os.path.join(CHECK_DIR, "KAN_pykan_tst", "params_kan_pykan.csv")
    if output_csv is None:
        output_csv = os.path.join(CHECK_DIR, "KAN_pykan_tst", "norm_out_kan_pykan.csv")
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    _run_reverse_check(input_csv, output_csv, label="KAN-pykan")


def reverse_check_mlp(input_csv=None, output_csv=None):
    if input_csv is None:
        input_csv = os.path.join(CHECK_DIR, "MLP_tst", "params_mlp.csv")
    if output_csv is None:
        output_csv = os.path.join(CHECK_DIR, "MLP_tst", "norm_out_mlp.csv")
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    _run_reverse_check(input_csv, output_csv, label="MLP")


if __name__ == "__main__":
    #reverse_check_2()
    #reverse_check_1()
    #reverse_check_3()
    #reverse_check_pykan()
    reverse_check_mlp()
