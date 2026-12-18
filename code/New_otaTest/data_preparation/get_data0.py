import os
import csv
import re
import math

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
SRC_DIR = os.path.join(PROJECT_DIR, "src")
CSV_DIR = os.path.join(PROJECT_DIR, "csv")

VDD = 1.8
VCM = 0.9
GAIN_THRESHOLD_DB = 10  # discard designs with DC gain below this


def extract_id(filename):
    match = re.search(r'_(\d+)$', os.path.splitext(filename)[0])
    return match.group(1) if match else None


def read_ac_file(path):
    """Read an ngspice wrdata AC file.
    Returns list of (freq, real, imag) tuples, skipping the header line.
    """
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0] == "frequency":
                continue
            try:
                rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
            except (ValueError, IndexError):
                continue
    return rows


def read_tran_file(path):
    """Read an ngspice wrdata transient file.
    Returns list of (time, v_out, v_inp) tuples.
    """
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0] == "time":
                continue
            try:
                rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
            except (ValueError, IndexError):
                continue
    return rows


def read_dc_file(path):
    """Read an ngspice wrdata DC file (single sweep point or multi-point).
    Returns the first numeric value in the second column.
    """
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts or not parts[0][0].isdigit() and parts[0][0] not in '-+':
                continue
            try:
                return float(parts[1])
            except (ValueError, IndexError):
                continue
    return None


# ---------------------------------------------------------------------------
# Step 1: delete low-gain designs across all simulation folders
# ---------------------------------------------------------------------------

def delete():
    acdc_data_dir = os.path.join(SRC_DIR, "acdc", "acdc")
    if not os.path.isdir(acdc_data_dir):
        return

    deleted = 0
    for filename in os.listdir(acdc_data_dir):
        path = os.path.join(acdc_data_dir, filename)
        try:
            rows = read_ac_file(path)
        except Exception:
            continue
        if not rows:
            continue

        # DC gain = magnitude at first (lowest) frequency point
        _, real, imag = rows[0]
        gain_db = 20 * math.log10(math.sqrt(real**2 + imag**2) + 1e-30)
        if gain_db >= GAIN_THRESHOLD_DB:
            continue

        design_id = extract_id(filename)
        if design_id is None:
            continue

        # Build list of all related files to delete
        to_delete = [
            (SRC_DIR, "acdc",      "acdc",   f"ota_acdc_{design_id}"),
            (SRC_DIR, "acdc",      "bp",     f"ota_acdc_{design_id}"),
            (SRC_DIR, "acdc",      "input",  f"ota_acdc_{design_id}.sp"),
            (SRC_DIR, "acdc",      "output", f"ota_acdc_{design_id}.log"),
            (SRC_DIR, "phase",     "pm",     f"ota_phase_{design_id}"),
            (SRC_DIR, "phase",     "input",  f"ota_phase_{design_id}.sp"),
            (SRC_DIR, "phase",     "output", f"ota_phase_{design_id}.log"),
            (SRC_DIR, "cmrr",      "cmrr",   f"ota_cmrr_{design_id}"),
            (SRC_DIR, "cmrr",      "input",  f"ota_cmrr_{design_id}.sp"),
            (SRC_DIR, "cmrr",      "output", f"ota_cmrr_{design_id}.log"),
            (SRC_DIR, "psrr",      "psrr",   f"ota_psrr_{design_id}"),
            (SRC_DIR, "psrr",      "input",  f"ota_psrr_{design_id}.sp"),
            (SRC_DIR, "psrr",      "output", f"ota_psrr_{design_id}.log"),

            (SRC_DIR, "power",     "power",  f"ota_power_{design_id}"),
            (SRC_DIR, "power",     "input",  f"ota_power_{design_id}.sp"),
            (SRC_DIR, "power",     "output", f"ota_power_{design_id}.log"),

        ]
        for parts in to_delete:
            p = os.path.join(*parts)
            if os.path.exists(p):
                os.remove(p)
        deleted += 1

    print(f"delete: removed {deleted} low-gain designs (threshold {GAIN_THRESHOLD_DB} dB)")


# ---------------------------------------------------------------------------
# Step 2: extract gain and UGBW from AC data; return ugbw_dict
# ---------------------------------------------------------------------------

def get_acdc():
    """Read src/acdc/acdc/ota_acdc_* files.
    Writes gain (dB) to src/acdc/acdc/ota_acdc_*.out
    Returns {design_id: ugbw_freq} for use by get_phase().
    """
    data_dir = os.path.join(SRC_DIR, "acdc", "acdc")
    ugbw_dict = {}
    total = 0

    for filename in sorted(os.listdir(data_dir)):
        if filename.endswith(".out"):
            continue
        path = os.path.join(data_dir, filename)
        design_id = extract_id(filename)
        if design_id is None:
            continue

        try:
            rows = read_ac_file(path)
        except Exception:
            continue
        if not rows:
            continue

        freqs = [r[0] for r in rows]
        gains_db = [20 * math.log10(math.sqrt(r[1]**2 + r[2]**2) + 1e-30) for r in rows]

        dc_gain = gains_db[0]
        if dc_gain < GAIN_THRESHOLD_DB:
            continue

        # Find UGBW: last frequency where gain crosses 0 dB from above
        ugbw = None
        for k in range(len(gains_db) - 1):
            if gains_db[k] >= 0 and gains_db[k + 1] < 0:
                # Linear interpolation
                f0, f1 = freqs[k], freqs[k + 1]
                g0, g1 = gains_db[k], gains_db[k + 1]
                ugbw = f0 + (f1 - f0) * (-g0) / (g1 - g0)
                break
        if ugbw is None:
            ugbw = freqs[-1]

        ugbw_dict[design_id] = ugbw

        out_path = os.path.join(data_dir, filename + ".out")
        with open(out_path, "w") as fw:
            fw.write(f"{dc_gain}\n")
        total += 1

    print(f"get_acdc: processed {total} files")
    return ugbw_dict


# ---------------------------------------------------------------------------
# Step 3: extract phase margin from phase data using ugbw_dict
# ---------------------------------------------------------------------------

def get_phase(ugbw_dict):
    """Read src/phase/pm/opamp_phase_* files.
    Writes PM (degrees) to src/phase/pm/opamp_phase_*.out
    """
    data_dir = os.path.join(SRC_DIR, "phase", "pm")
    total = 0

    for filename in sorted(os.listdir(data_dir)):
        if filename.endswith(".out"):
            continue
        design_id = extract_id(filename)
        if design_id is None or design_id not in ugbw_dict:
            continue

        path = os.path.join(data_dir, filename)
        try:
            rows = read_ac_file(path)
        except Exception:
            continue
        if not rows:
            continue

        ugbw = ugbw_dict[design_id]
        freqs = [r[0] for r in rows]

        # Find the two points straddling UGBW for phase interpolation
        phase_at_ugbw = None
        for k in range(len(freqs) - 1):
            if freqs[k] <= ugbw <= freqs[k + 1]:
                t = (ugbw - freqs[k]) / (freqs[k + 1] - freqs[k] + 1e-30)
                ph0 = math.atan2(rows[k][2],   rows[k][1])
                ph1 = math.atan2(rows[k+1][2], rows[k+1][1])
                phase_rad = ph0 + t * (ph1 - ph0)
                phase_at_ugbw = math.degrees(phase_rad)
                break
        if phase_at_ugbw is None:
            phase_at_ugbw = math.degrees(math.atan2(rows[-1][2], rows[-1][1]))

        pm = 180.0 - abs(phase_at_ugbw)

        out_path = os.path.join(data_dir, filename + ".out")
        with open(out_path, "w") as fw:
            fw.write(f"{pm}\n")
        total += 1

    print(f"get_phase: processed {total} files")


# ---------------------------------------------------------------------------
# Step 4: extract CMRR
# ---------------------------------------------------------------------------

def get_cmrr(ugbw_dict):
    """Read src/cmrr/cmrr/ota_cmrr_* and src/acdc/acdc/ota_acdc_*.out.
    CMRR (dB) = Adm_dc - Acm_dc.
    Writes CMRR to src/cmrr/cmrr/ota_cmrr_*.out
    """
    cmrr_dir = os.path.join(SRC_DIR, "cmrr", "cmrr")
    adm_dir  = os.path.join(SRC_DIR, "acdc", "acdc")
    total = 0

    for filename in sorted(os.listdir(cmrr_dir)):
        if filename.endswith(".out"):
            continue
        design_id = extract_id(filename)
        if design_id is None:
            continue

        # Read Adm (DC gain) from previously written .out file
        adm_out = os.path.join(adm_dir, f"ota_acdc_{design_id}.out")
        if not os.path.exists(adm_out):
            continue
        try:
            with open(adm_out) as f:
                adm_db = float(f.readline().strip())
        except Exception:
            continue

        # Read Acm from cmrr wrdata file
        path = os.path.join(cmrr_dir, filename)
        try:
            rows = read_ac_file(path)
        except Exception:
            continue
        if not rows:
            continue

        _, real, imag = rows[0]
        acm_mag = math.sqrt(real**2 + imag**2)
        acm_db = 20 * math.log10(acm_mag + 1e-30)
        cmrr = adm_db - acm_db

        out_path = os.path.join(cmrr_dir, filename + ".out")
        
        with open(out_path, "w") as fw:
            fw.write(f"{cmrr}\n")
        total += 1

    print(f"get_cmrr: processed {total} files")


# ---------------------------------------------------------------------------
# Step 5: extract PSRR
# ---------------------------------------------------------------------------

def get_psrr():
    """Read src/psrr/psrr/ota_psrr_* and src/acdc/acdc/ota_acdc_*.out.
    PSRR (dB) = Adm_dc - Apsrr_dc.
    Writes PSRR to src/psrr/psrr/ota_psrr_*.out
    """
    psrr_dir = os.path.join(SRC_DIR, "psrr", "psrr")
    adm_dir  = os.path.join(SRC_DIR, "acdc", "acdc")
    total = 0

    for filename in sorted(os.listdir(psrr_dir)):
        if filename.endswith(".out"):
            continue
        design_id = extract_id(filename)
        if design_id is None:
            continue

        adm_out = os.path.join(adm_dir, f"ota_acdc_{design_id}.out")
        if not os.path.exists(adm_out):
            continue
        try:
            with open(adm_out) as f:
                adm_db = float(f.readline().strip())
        except Exception:
            continue

        path = os.path.join(psrr_dir, filename)
        try:
            rows = read_ac_file(path)
        except Exception:
            continue
        if not rows:
            continue

        _, real, imag = rows[0]
        apsrr_mag = math.sqrt(real**2 + imag**2)
        apsrr_db = 20 * math.log10(apsrr_mag + 1e-30)
        psrr = adm_db - apsrr_db

        out_path = os.path.join(psrr_dir, filename + ".out")
        with open(out_path, "w") as fw:
            fw.write(f"{psrr}\n")
        total += 1

    print(f"get_psrr: processed {total} files")


# ---------------------------------------------------------------------------
# Step 6: extract slew rate from transient data
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Step 7: extract power from DC data
# ---------------------------------------------------------------------------

def get_power():
    """Read src/power/power/opamp_power_* DC files.
    Power = |I(Vdd)| * VDD.
    Writes power to src/power/power/opamp_power_*.out
    """
    power_dir = os.path.join(SRC_DIR, "power", "power")
    total = 0

    for filename in sorted(os.listdir(power_dir)):
        if filename.endswith(".out"):
            continue
        path = os.path.join(power_dir, filename)
        try:
            i_vdd = read_dc_file(path)
        except Exception:
            continue
        if i_vdd is None:
            continue

        power = abs(i_vdd) * VDD

        out_path = os.path.join(power_dir, filename + ".out")
        with open(out_path, "w") as fw:
            fw.write(f"{power}\n")
        total += 1

    print(f"get_power: processed {total} files")


# ---------------------------------------------------------------------------
# Step 8: extract systematic offset from DC unity-gain data
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Step 9: assemble norm_dataset.csv (specs)
# ---------------------------------------------------------------------------

def input_csv_generation():
    """Read one .out scalar file per spec per design and write norm_dataset.csv.
    Columns: gain, ugbw, pm, psrr, cmrr, power
    """
    spec_dirs = {
        "gain":       (SRC_DIR, "acdc",      "acdc",   "ota_acdc"),
        "ugbw":       (SRC_DIR, "acdc",      "acdc",   "ota_acdc"),   # derived from ugbw_dict
        "pm":         (SRC_DIR, "phase",     "pm",     "ota_phase"),
        "cmrr":       (SRC_DIR, "cmrr",      "cmrr",   "ota_cmrr"),
        "psrr":       (SRC_DIR, "psrr",      "psrr",   "ota_psrr"),
        
        "power":      (SRC_DIR, "power",     "power",  "ota_power"),
        
    }

    # ugbw is stored in a separate dict; we need to re-derive it here
    # by reading the AC data files again
    ugbw_map = {}
    acdc_dir = os.path.join(SRC_DIR, "acdc", "acdc")
    for fname in os.listdir(acdc_dir):
        if fname.endswith(".out"):
            continue
        did = extract_id(fname)
        if did is None:
            continue
        try:
            rows = read_ac_file(os.path.join(acdc_dir, fname))
            freqs = [r[0] for r in rows]
            gains = [20 * math.log10(math.sqrt(r[1]**2 + r[2]**2) + 1e-30) for r in rows]
            for k in range(len(gains) - 1):
                if gains[k] >= 0 and gains[k + 1] < 0:
                    f0, f1, g0, g1 = freqs[k], freqs[k+1], gains[k], gains[k+1]
                    ugbw_map[did] = f0 + (f1 - f0) * (-g0) / (g1 - g0)
                    break
            if did not in ugbw_map:
                ugbw_map[did] = freqs[-1]
        except Exception:
            continue

    def read_out(base_dir, folder1, folder2, prefix, design_id):
        path = os.path.join(base_dir, folder1, folder2, f"{prefix}_{design_id}.out")
        if not os.path.exists(path):
            return "NaN"
        try:
            with open(path) as f:
                val = f.readline().strip()
            return val if val else "NaN"
        except Exception:
            return "NaN"

    # Collect all design IDs from acdc/acdc .out files
    design_ids = sorted(
        {extract_id(f) for f in os.listdir(acdc_dir) if f.endswith(".out")},
        key=lambda x: int(x)
    )
    # REVISION FIX (row alignment): keep only designs whose input netlist exists, so that
    # norm_dataset.csv and params_dataset.csv are written from exactly the same ID list.
    # Previously output_csv_generation() skipped IDs without a .sp file while this function did
    # not, which shifted every params row after the first missing ID (31.6 % of rows).
    sp_dir = os.path.join(SRC_DIR, "acdc", "input")
    n_before = len(design_ids)
    design_ids = [d for d in design_ids if os.path.exists(os.path.join(sp_dir, f"ota_acdc_{d}.sp"))]
    if len(design_ids) != n_before:
        print(f"input_csv_generation: dropped {n_before - len(design_ids)} designs without a .sp netlist")

    os.makedirs(CSV_DIR, exist_ok=True)
    output_path = os.path.join(CSV_DIR, "norm_dataset.csv")

    with open(output_path, "w", newline="") as outfile:
        writer = csv.writer(outfile)
        for did in design_ids:
            gain   = read_out(SRC_DIR, "acdc",      "acdc",   "ota_acdc",   did)
            ugbw   = str(ugbw_map.get(did, "NaN"))
            pm     = read_out(SRC_DIR, "phase",     "pm",     "ota_phase",  did)
            cmrr   = read_out(SRC_DIR, "cmrr",      "cmrr",   "ota_cmrr",   did)
            psrr   = read_out(SRC_DIR, "psrr",      "psrr",   "ota_psrr",   did)
            
            
            power  = read_out(SRC_DIR, "power",     "power",  "ota_power",  did)
            writer.writerow([gain, ugbw, pm, cmrr, psrr,  power])

    print(f"norm_dataset.csv: {len(design_ids)} rows → {output_path}")
    return design_ids


# ---------------------------------------------------------------------------
# Step 10: assemble params_dataset.csv (design parameters from .sp files)
# ---------------------------------------------------------------------------

def output_csv_generation(design_ids):
    """Read .param lines from src/acdc/input/ota_acdc_*.sp and write params_dataset.csv.
    Columns: w1, w2, w3, w4, w6, w7, l1, l2, l3, l4, l6, l7, cc, ib
    """
    input_dir  = os.path.join(SRC_DIR, "acdc", "input")
    output_path = os.path.join(CSV_DIR, "params_dataset.csv")
    param_keys  = ["w1", "w2", "w3", "w4", "w6", "w7", "l1", "l2", "l3", "l4", "l6", "l7", "cc", "ib"]

    # Maps .param name in .sp file → param key
    param_map = {f"param_{k}": k for k in param_keys if k not in ("cc", "ib")}
    param_map["cc"] = "cc"
    param_map["ibias"] = "ib"

    os.makedirs(CSV_DIR, exist_ok=True)

    with open(output_path, "w", newline="") as outfile:
        writer = csv.writer(outfile)
        writer.writerow(param_keys)

        for did in design_ids:
            sp_path = os.path.join(input_dir, f"ota_acdc_{did}.sp")
            if not os.path.exists(sp_path):
                # must never happen after the fix in input_csv_generation(): skipping here would
                # shift all following rows relative to norm_dataset.csv
                raise RuntimeError(f"missing netlist for design {did}: CSVs would be misaligned")

            params = {}
            with open(sp_path) as f:
                for line in f:
                    line = line.strip()
                    if not line.startswith(".param "):
                        continue
                    # e.g. ".param param_w1=1.2575e-06"
                    m = re.match(r'\.param\s+(\S+)=(\S+)', line)
                    if not m:
                        continue
                    name, val = m.group(1), m.group(2)
                    if name in param_map:
                        params[param_map[name]] = val

            row = [params.get(k, "NaN") for k in param_keys]
            writer.writerow(row)

    print(f"params_dataset.csv: {len(design_ids)} rows → {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Step 1: delete low-gain designs ===")
    delete()
    print("=== Step 2: extract gain + UGBW ===")
    ugbw_dict = get_acdc()
    print("=== Step 3: extract phase margin ===")
    get_phase(ugbw_dict)
    print("=== Step 4: extract CMRR ===")
    get_cmrr(ugbw_dict)
    print("=== Step 5: extract PSRR ===")
    get_psrr()

    print("=== Step 6: extract power ===")
    get_power()

    print("=== Step 7: generate norm_dataset.csv ===")
    design_ids = input_csv_generation()
    print("=== Step 8: generate params_dataset.csv ===")
    output_csv_generation(design_ids)
    print("Done.")
