import os
from math import fabs
import csv
import re
import time
import math

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
SRC_DIR = os.path.join(PROJECT_DIR, "src")
CSV_DIR = os.path.join(PROJECT_DIR, "csv")

# Minimum gain threshold (dB) -- designs below this are discarded
GAIN_THRESHOLD = 10

def extract_design_id(filename):
    """Extract the numeric design ID from a filename like 'opamp_acdc_26939.log'."""
    match = re.search(r'_(\d+)\.\w+$', filename)
    return match.group(1) if match else filename

def safe_remove(file_path):
    """Remove a file if it exists and handle errors."""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            print(f"Removed: {file_path}")
        else:
            print(f"File not found: {file_path}")
    except Exception as e:
        print(f"Error deleting {file_path}: {e}")

def delete():
    l = os.listdir(os.path.join(SRC_DIR, "acdc", "output"))
    for filename in l:
        file_path = os.path.join(SRC_DIR, "acdc", "output", filename)

        with open(file_path, "r") as f:
            fcontent = f.readlines()

        flag_init = 0
        for line in fcontent:
            splited_line = line.split()

            if splited_line and splited_line[0] == "frequency":
                continue
            if len(splited_line) > 2 and splited_line[0] == "1.000e+00" and flag_init == 0:
                flag_init = 1

                name = filename[:-4]
                print("----------------------------------------------")
                print(name)
                print(name[11:])

                if float(splited_line[1]) < GAIN_THRESHOLD:
                    name = filename[:-4]  # Remove ".out" extension
                    print("----------------------------------------------")
                    print(name)

                    # Delete files
                    safe_remove(os.path.join(SRC_DIR, "acdc", "output", filename))
                    safe_remove(os.path.join(SRC_DIR, "acdc", "input", name + ".sp"))
                    safe_remove(os.path.join(SRC_DIR, "acdc", "acdc", name + ".out"))
                    safe_remove(os.path.join(SRC_DIR, "acdc", "bp", "opamp_bp_" + name[11:] + ".out"))

                    safe_remove(os.path.join(SRC_DIR, "phase", "input", "opamp_phase_" + name[11:] + ".sp"))
                    safe_remove(os.path.join(SRC_DIR, "phase", "output", "opamp_phase_" + name[11:] + ".log"))
                    safe_remove(os.path.join(SRC_DIR, "phase", "pm", "opamp_phase_" + name[11:] + ".out"))

                    safe_remove(os.path.join(SRC_DIR, "cmrr", "output", "opamp_cmrr_" + name[11:] + ".log"))
                    safe_remove(os.path.join(SRC_DIR, "cmrr", "input", "opamp_cmrr_" + name[11:] + ".sp"))
                    safe_remove(os.path.join(SRC_DIR, "cmrr", "cmrr", "opamp_cmrr_" + name[11:] + ".out"))

                    safe_remove(os.path.join(SRC_DIR, "psrr", "output", "opamp_psrr_" + name[11:] + ".log"))
                    safe_remove(os.path.join(SRC_DIR, "psrr", "input", "opamp_psrr_" + name[11:] + ".sp"))
                    safe_remove(os.path.join(SRC_DIR, "psrr", "psrr", "opamp_psrr_" + name[11:] + ".out"))

                    safe_remove(os.path.join(SRC_DIR, "settling_time", "output", "opamp_st_" + name[11:] + ".log"))
                    safe_remove(os.path.join(SRC_DIR, "settling_time", "input", "opamp_st_" + name[11:] + ".sp"))
                    safe_remove(os.path.join(SRC_DIR, "settling_time", "st", "opamp_st_" + name[11:] + ".out"))

                    safe_remove(os.path.join(SRC_DIR, "power", "output", "opamp_power_" + name[11:] + ".log"))
                    safe_remove(os.path.join(SRC_DIR, "power", "input", "opamp_power_" + name[11:] + ".sp"))
                    safe_remove(os.path.join(SRC_DIR, "power", "power", "opamp_power_" + name[11:] + ".out"))

                    safe_remove(os.path.join(SRC_DIR, "offset", "output", "opamp_offset_" + name[11:] + ".log"))
                    safe_remove(os.path.join(SRC_DIR, "offset", "input", "opamp_offset_" + name[11:] + ".sp"))
                    safe_remove(os.path.join(SRC_DIR, "offset", "offset", "opamp_offset_" + name[11:] + ".out"))


def get_acdc2():
    l = os.listdir(os.path.join(SRC_DIR, "acdc", "output"))
    phi_dic = {}
    gain = None  # Initialize gain
    for filename in l:
        fcontent = open(os.path.join(SRC_DIR, "acdc", "output", filename), "r").readlines()
        fwrite = open(os.path.join(SRC_DIR, "acdc", "acdc", filename[:-4] + ".out"), "w")
        flag_init = 0
        for line in fcontent:
            splited_line = line.split()
            if splited_line and splited_line[0] == "frequency":
                continue
            if len(splited_line) > 2:
                if splited_line[0] and splited_line[0] == "1.000e+00" and flag_init == 0:
                    flag_init = 1
                    if float(splited_line[1]) < GAIN_THRESHOLD:
                        break
                    fwrite.write(str(float(splited_line[1])))
                    gain = float(splited_line[1])
        fwrite.close()
    return gain



def get_acdc():
    l = os.listdir(os.path.join(SRC_DIR, "acdc", "output"))
    total = len(l)
    phi_dic = {}
    for idx, filename in enumerate(l):
        if idx % 500 == 0:
            print(f"get_acdc: {idx}/{total}")

        minus_start = 0
        minus_end = 0
        fcontent = open(os.path.join(SRC_DIR, "acdc", "output", filename), "r").readlines()
        fwrite = open(os.path.join(SRC_DIR, "acdc", "acdc", filename[:-4] + ".out"), "w")
        k = 0
        flag_m = 0
        flag_init = 0
        db_list = []
        freq_list = []
        m_db = None
        m_freq = None
        p_db = None
        p_freq = None
        for line in fcontent:
            splited_line = line.split()
            k += 1
            if splited_line != [] and splited_line[0] == "frequency":
                freqk = k
                continue
            if len(splited_line) > 2:

                if splited_line[0] != '' and splited_line[0]== "1.000e+00" and flag_init == 0:
                    flag_init = 1

                    if(float(splited_line[1]) < GAIN_THRESHOLD):
                        break
                    fwrite.write(str(float(splited_line[1])))
                    gain = splited_line[1]
                    continue
                if splited_line[1] != '' and splited_line[1][0] == "-" and splited_line[1][2:6] != "----" and flag_m == 0:
                    flag_m = 1

                    m_freq = float(splited_line[0])

                    m_db = float(splited_line[1])

                    minus_end = k + 10
                    minus_start = k

                if minus_start < k < minus_end:
                    p_ind = 2*minus_start - k - 1
                    if k == minus_start + 1 and p_ind >= 0:
                        p_parts = fcontent[p_ind].split()
                        if len(p_parts) >= 2:
                            try:
                                # Frequency where gain approaches 0 dB on the positive side
                                p_freq = float(p_parts[0])
                                # Gain value at 0 dB on the positive side
                                p_db = float(p_parts[1])
                            except ValueError:
                                pass
        if m_db is not None and p_db is not None:
            if fabs(m_db) < fabs(p_db):
                phi_dic[extract_design_id(filename)] = m_freq
            else:
                phi_dic[extract_design_id(filename)] = p_freq
        fwrite.close()

    return phi_dic

def getcmrr():
    acm_val = get_Acm()
    l = os.listdir(os.path.join(SRC_DIR, "acdc", "output"))
    print(f"getcmrr: processing {len(l)} files")
    phi_dic = {}
    for filename in l:
        minus_start = 0
        minus_end = 0
        fcontent = open(os.path.join(SRC_DIR, "acdc", "output", filename), "r").readlines()
        name = filename[:-4]
        fwrite = open(os.path.join(SRC_DIR, "cmrr", "cmrr", "opamp_cmrr_" + name[11:] + ".out"), "w")
        k = 0
        flag_m = 0
        flag_init = 0
        db_list = []
        freq_list = []
        for line in fcontent:
            splited_line = line.split()
            k += 1
            if splited_line != [] and splited_line[0] == "frequency":
                freqk = k
                continue
            if len(splited_line) > 2:
                if splited_line[0] != '' and splited_line[0]== "1.000e+00" and flag_init == 0:
                    flag_init = 1

                    cmmr = float(splited_line[1]) + acm_val
                    fwrite.write(str(cmmr))
                    continue
        fwrite.close()

def get_bp():
    l = os.listdir(os.path.join(SRC_DIR, "acdc", "output"))
    print(f"get_bp: processing {len(l)} files")
    bandwidth_dic = {}
    for filename in l:
        fcontent = open(os.path.join(SRC_DIR, "acdc", "output", filename), "r").readlines()
        name = filename[:-4]
        fwrite = open(os.path.join(SRC_DIR, "acdc", "bp", "opamp_bp_" + name[11:] + ".out"), "w")
        max_gain = -float("inf")  # Maximum gain
        bw_freq = None  # Bandwidth (-3 dB)

        freq_list = []
        gain_list = []

        for line in fcontent:
            splited_line = line.split()
            if not splited_line:
                continue

            if splited_line[0] == "frequency":
                continue

            try:
                freq = float(splited_line[0])
                gain = float(splited_line[1])
            except ValueError:
                continue  # Skip malformed lines

            freq_list.append(freq)
            gain_list.append(gain)

            # Update maximum gain
            if gain > max_gain:
                max_gain = gain

        # Compute bandwidth (-3 dB)
        gain_3db = max_gain - 3


        for i in range(len(gain_list) - 1):
            if gain_list[i] <= 0 :
                bw_freq = freq_list[i]  # BW approximation in Hz
                break
        # Store results
        bandwidth_dic[filename[:-4]] = bw_freq

        # Write to output file
        fwrite.write(f"{bw_freq}\n")
        fwrite.close()
    return bandwidth_dic

def get_phase(phi_dic):
    l = os.listdir(os.path.join(SRC_DIR, "phase", "output"))
    total = len(l)
    for idx, filename in enumerate(l):
        if idx % 500 == 0:
            print(f"get_phase: {idx}/{total}")
        minus_start = 0
        minus_end = 0
        fcontent = open(os.path.join(SRC_DIR, "phase", "output", filename), "r").readlines()
        fwrite = open(os.path.join(SRC_DIR, "phase", "pm", filename[:-4] + ".out"), "w")
        phi_key = extract_design_id(filename)
        if phi_key not in phi_dic:
            fwrite.close()
            continue
        phi_list = []
        freq_list = []
        flag_m = 0
        k = 0
        PM = None
        for line in fcontent:
            splited_line = line.split()
            k += 1
            if splited_line != [] and splited_line[0] == "frequency":
                freqk = k
                continue
            if len(splited_line) > 2:
                if len(splited_line[0]) > 4:
                    if splited_line[0][-3] == "+" and float(splited_line[0]) == phi_dic[phi_key] and flag_m == 0:
                        flag_m = 1
                        freq_list.append(float(splited_line[0]))
                        phi_list.append(float(splited_line[1]))
                        PM = float(180.0 - fabs(57.29577*float(splited_line[1])))
                        minus_end = k + 10
                        minus_start = k
                    if minus_start < k < minus_end:
                        p_ind = 2*minus_start - k - 1
                        freq_list.append(float(splited_line[0]))
                        phi_list.append(float(splited_line[1]))
        L = list(zip(freq_list, phi_list))
        L.sort(key=lambda x: x[0])
        j =0
        for (freq, phi) in L:
            phi_list[j] = phi
            j += 1
        if PM is not None:
            fwrite.write(str(PM))
        fwrite.close()

def get_Acm():
    l = os.listdir(os.path.join(SRC_DIR, "cmrr", "output"))
    phi_dic = {}
    for filename in l:
        minus_start = 0
        minus_end = 0
        fcontent = open(os.path.join(SRC_DIR, "cmrr", "output", filename), "r").readlines()
        k = 0
        flag_m = 0
        flag_init = 0
        Acm = 0
        db_list = []
        freq_list = []
        for line in fcontent:
            splited_line = line.split()
            k += 1
            if splited_line != [] and splited_line[0] == "frequency":
                freqk = k
                continue
            if len(splited_line) > 2:
                if splited_line[0] != '' and splited_line[0][0] == "1" and flag_init == 0:
                    flag_init = 1
                    Acm = -20*math.log10(float(splited_line[1]))
                    continue
        return Acm

def get_psrr():
    Ad = float(get_acdc2())
    l = os.listdir(os.path.join(SRC_DIR, "psrr", "output"))
    print(f"get_psrr: processing {len(l)} files (Ad={Ad:.2f}dB)")
    for filename in l:
        fcontent = open(os.path.join(SRC_DIR, "psrr", "output", filename), "r").readlines()
        fwrite = open(os.path.join(SRC_DIR, "psrr", "psrr", filename[:-4] + ".out"), "w")
        k = 0
        flag_m = 0
        flag_init = 0
        db_list = []
        freq_list = []
        for line in fcontent:
            splited_line = line.split()
            k += 1
            if splited_line != [] and splited_line[0] == "frequency":
                freqk = k
                continue
            if len(splited_line) > 2:
                if splited_line[0] != '' and splited_line[0][0] == "1" and flag_init == 0:
                    flag_init = 1
                    valpsrr = Ad - 20*math.log10(abs(float(splited_line[1])))
                    fwrite.write(str(valpsrr))
                    continue
        fwrite.close()

def get_settling_time():
    input_dir = os.path.join(SRC_DIR, "settling_time", "output")
    output_dir = os.path.join(SRC_DIR, "settling_time", "st")

    # Create output directory if needed
    os.makedirs(output_dir, exist_ok=True)

    settling_time_dic = {}

    for filename in os.listdir(input_dir):
        file_path = os.path.join(input_dir, filename)

        # Read file
        with open(file_path, "r") as f:
            fcontent = f.readlines()

        name = filename[:-4]  # Remove ".out" extension
        output_file_path = os.path.join(output_dir, filename[:-4] + ".out")

        time_list = []
        value_list = []

        for line in fcontent:
            splited_line = line.split()
            if not splited_line:
                continue  # Skip empty lines

            try:
                # .print format: index  time  v(net6)
                if len(splited_line) >= 3:
                    time = float(splited_line[1])
                    value = float(splited_line[2])
                else:
                    time = float(splited_line[0])
                    value = float(splited_line[1])
            except (ValueError, IndexError):
                continue  # Skip malformed lines

            time_list.append(time)
            value_list.append(value)

        # Check if lists are empty
        if not time_list or not value_list:
            print(f"Empty or corrupted file: {filename}")
            continue

        # Find settling time (1% error relative to final value)
        final_value = value_list[-1]
        tolerance = 0.01 * abs(final_value)
        settling_time = None
        converted_value = None

        # Search backwards: find the last time the signal was outside tolerance
        for i in range(len(value_list) - 1, -1, -1):
            if abs(value_list[i] - final_value) > tolerance:
                # Settling time is the next sample after this point
                if i + 1 < len(time_list):
                    settling_time = time_list[i + 1]
                else:
                    settling_time = time_list[i]
                converted_value = "{:.20f}".format(settling_time)
                break

        if converted_value is None:
            # Signal never left tolerance band -- settling time is 0
            converted_value = "{:.20f}".format(0.0)

        settling_time_dic[name] = converted_value

        # Write to output file
        with open(output_file_path, "w") as fwrite:
            fwrite.write(f"{converted_value}")

    print("Settling time extraction complete.")
    return settling_time_dic

def get_power():
    input_dir = os.path.join(SRC_DIR, "power", "output")
    output_dir = os.path.join(SRC_DIR, "power", "power")
    os.makedirs(output_dir, exist_ok=True)

    for filename in os.listdir(input_dir):
        if not filename.endswith(".log"):
            continue
        file_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename[:-4] + ".out")

        try:
            with open(file_path, "r") as f:
                fcontent = f.readlines()

            vdd_current = None
            for line in fcontent:
                lower_line = line.lower()
                if "i(vdd)" in lower_line or "i(v.vdd)" in lower_line:
                    parts = line.split()
                    for part in parts:
                        try:
                            val = float(part)
                            vdd_current = val
                            break
                        except ValueError:
                            continue
                # Also check for vdd current in operating point table format
                if vdd_current is None and "vdd#branch" in lower_line:
                    parts = line.split()
                    for part in parts:
                        try:
                            val = float(part)
                            vdd_current = val
                            break
                        except ValueError:
                            continue

            if vdd_current is not None:
                power = abs(vdd_current) * 1.2  # P = |I_VDD| * VDD
                with open(output_path, "w") as fwrite:
                    fwrite.write(str(power))
            else:
                print(f"Could not extract VDD current from {filename}")

        except Exception as e:
            print(f"Error processing {filename}: {e}")

    print("Power extraction complete.")

def get_offset():
    input_dir = os.path.join(SRC_DIR, "offset", "output")
    output_dir = os.path.join(SRC_DIR, "offset", "offset")
    os.makedirs(output_dir, exist_ok=True)

    for filename in os.listdir(input_dir):
        if not filename.endswith(".log"):
            continue
        file_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename[:-4] + ".out")

        try:
            with open(file_path, "r") as f:
                lines = f.readlines()

            voltages = {}
            for line in lines:
                lower = line.lower().strip()
                for node in ['net6', 'inp']:
                    if node in lower:
                        parts = line.split()
                        for p in reversed(parts):
                            try:
                                voltages[node] = float(p)
                                break
                            except ValueError:
                                continue

            if 'net6' in voltages and 'inp' in voltages:
                offset = abs(voltages['net6'] - voltages['inp'])
                with open(output_path, "w") as fwrite:
                    fwrite.write(str(offset))
            else:
                print(f"Could not extract offset from {filename}")

        except Exception as e:
            print(f"Error processing {filename}: {e}")

    print("Offset extraction complete.")

def input_csv_generation():
    # Define directory paths
    paths = {
        "acdc": os.path.join(SRC_DIR, "acdc", "acdc"),
        "bp": os.path.join(SRC_DIR, "acdc", "bp"),
        "pm": os.path.join(SRC_DIR, "phase", "pm"),
        "cmrr": os.path.join(SRC_DIR, "cmrr", "cmrr"),
        "psrr": os.path.join(SRC_DIR, "psrr", "psrr"),
        "settling_time": os.path.join(SRC_DIR, "settling_time", "st"),
        "power": os.path.join(SRC_DIR, "power", "power"),
        "offset": os.path.join(SRC_DIR, "offset", "offset")
    }

    # Check folder existence and list files
    file_lists = {key: os.listdir(path) if os.path.exists(path) else [] for key, path in paths.items()}

    # Dictionary to store files by key
    filedic = {}

    # Extract numeric key from filename
    def extract_key(filename):
        match = re.search(r'(\d+)', filename)  # Search for a number in the filename
        return int(match.group(1)) if match else None

    # Associate each file with its unique key
    for category, file_list in file_lists.items():
        for filename in file_list:
            key = extract_key(filename)
            if key is not None:
                if key not in filedic:
                    filedic[key] = {}
                filedic[key][category] = filename  # Store file under the correct category

    # Generate CSV file with extracted values
    output_path = os.path.join(CSV_DIR, "norm_dataset.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", newline="") as outfile:
        csv_writer = csv.writer(outfile, dialect="excel")

        for key in sorted(filedic.keys()):
            row = []
            for category in paths.keys():
                filename = filedic[key].get(category, "")  # Get file associated with this category
                file_path = os.path.join(paths[category], filename) if filename else ""

                if filename and os.path.isfile(file_path):
                    try:
                        with open(file_path, "r") as f:
                            content = f.readline().strip().split()  # Read first line and split values
                            row.append(content[0] if content else "NaN")  # Take first value or "NaN" if empty
                    except Exception as e:
                        print(f"Error reading file {file_path}: {e}")
                        row.append("NaN")
                else:
                    row.append("NaN")  # If file is missing, use "NaN"

            csv_writer.writerow(row)

    print(f"CSV generation complete: {output_path}")
    return filedic


def output_csv_generation(filedic):
    """Extract design parameters (ibia, widths, ln4, lp12) from SPICE netlists."""
    path1 = os.path.join(SRC_DIR, "acdc", "input")
    output_file = os.path.join(CSV_DIR, "params_dataset.csv")

    if not os.path.exists(path1):
        print(f"Input path {path1} does not exist.")
        return

    # Mapping: mosfet number -> parameter name for width
    width_param = {
        "1": "wn1", "2": "wn2", "3": "wn3",
        "4": "wn4", "5": "wn4",
        "6": "wn6", "7": "wn6",
        "8": "wp8",
        "9": "wp9", "10": "wp9",
        "11": "wp11", "14": "wp11",
        "12": "wp12", "13": "wp12",
    }

    # Column order for the output CSV
    param_order = ["ibia", "wn1", "wn2", "wn3", "wn4", "ln4", "wn6", "wp8", "wp9", "wp11", "wp12", "lp12"]

    try:
        with open(output_file, "w", newline="") as outfile:
            csv_writer = csv.writer(outfile, dialect="excel")
            csv_writer.writerow(param_order)

            for item in sorted(filedic.keys()):
                filename1 = filedic[item].get("acdc", "")[:-4] + ".sp"
                file_path = os.path.join(path1, filename1)

                if not os.path.exists(file_path):
                    print(f"File not found: {file_path}")
                    continue

                params = {}
                with open(file_path, "r") as infile:
                    for line in infile:
                        line = line.strip()
                        if line.startswith("m"):
                            tokens = line.split()
                            mosfet_num = tokens[0][1:]  # number after 'm'
                            w_val = None
                            l_val = None
                            for token in tokens:
                                if token.startswith("w="):
                                    w_val = token[2:]
                                elif token.startswith("l="):
                                    l_val = token[2:]

                            # Store width
                            if mosfet_num in width_param and w_val:
                                params[width_param[mosfet_num]] = w_val

                            # Store variable lengths (ln4 from m4, lp12 from m12)
                            if mosfet_num == "4" and l_val:
                                params["ln4"] = l_val
                            if mosfet_num == "12" and l_val:
                                params["lp12"] = l_val

                        elif line.startswith("Ibias"):
                            tokens = line.split()
                            params["ibia"] = tokens[-1]

                def _to_micro(val_str):
                    try:
                        return f"{float(val_str) * 1e6:.6g}"
                    except (ValueError, TypeError):
                        return "NaN"
                row = [_to_micro(params.get(p, "NaN")) for p in param_order]
                csv_writer.writerow(row)

        print(f"File generated successfully: {output_file}")
    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    print("=== Step 1/11: delete low-gain designs ===")
    delete()
    print("=== Step 2/11: get_acdc ===")
    phi_dic = get_acdc()
    print("=== Step 3/11: get_phase ===")
    get_phase(phi_dic)
    print("=== Step 4/11: get_bp ===")
    get_bp()
    print("=== Step 5/11: get_psrr ===")
    get_psrr()
    print("=== Step 6/11: getcmrr ===")
    getcmrr()
    print("=== Step 9/11: get_settling_time ===")
    get_settling_time()
    print("=== Step 10/11: get_power ===")
    get_power()
    print("=== Step 11/11: get_offset ===")
    get_offset()
    print("=== Generating CSVs ===")
    filedic = input_csv_generation()
    output_csv_generation(filedic)
