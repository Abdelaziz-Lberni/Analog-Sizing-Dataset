import random
import os
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

# Load the dataset
dff = pd.read_csv(os.path.join(SCRIPT_DIR, "input_data_sym_opamp.csv"))


# drop out the duplicated data
df = dff.drop_duplicates()


# List of columns to modify by 5%
columns_to_extend = ['ibia', 'wn6', 'wp12', 'lp12', 'wn4', 'ln4', 'wn1', 'wn2', 'wn3', 'wp8','wp9','wp11']

"""

# list to store new data
new_data = []

# Generate x variations for each row
for _, row in df.iterrows():
    for _ in range(1):  # Create x new random variations per row
        new_row = row.copy()  # Copy original row
        for col in columns_to_extend:
            base_value = row[col]
            if base_value != 0:
                new_value = random.uniform(base_value * 0.95, base_value * 1.05)
            else:
                new_value = 0  # Keep zero values as zero to avoid unintended variations

            # Format small numbers in scientific notation to prevent rounding issues
            if abs(new_value) < 1e-9:
                new_row[col] = f"{new_value:.2e}"

            else:
                new_row[col] = round(new_value, 10)

        new_data.append(new_row)

# Convert new data to DataFrame
df_new = pd.DataFrame(new_data)

"""
# Append new data to the original dataset
#df_extended = pd.concat([df, df_new], ignore_index=True)
df_extended =df
# Save the updated dataset
df_extended.to_csv(os.path.join(PROJECT_DIR, "data_extended_opamp.csv"), index=False)


file_list = ["opamp_acdc.sp", "opamp_phase.sp", "opamp_cmrr.sp", "opamp_psrr.sp", "opamp_st.sp", "opamp_power.sp", "opamp_offset.sp"]
folder_list = ["acdc", "phase", "cmrr", "psrr", "settling_time", "power", "offset"]


# Load the DataFrame df
df = pd.read_csv(os.path.join(PROJECT_DIR, "data_extended_opamp.csv"))

# only 2 decimal places
def format_number(num):
    return f"{num:.2e}"
#ibia	wn1	wn2	wn3	wn4	wn6	wp8	wp9	wp11	wp12

# Extract the cleaned columns as lists
wn1_list = df["wn1"].tolist()
wn2_list = df["wn2"].tolist()
wn3_list = df["wn3"].tolist()
wn4_list = df["wn4"].tolist()
wn6_list = df["wn6"].tolist()
wp8_list = df["wp8"].tolist()
wp9_list = df["wp9"].tolist()
wp11_list = df["wp11"].tolist()
ib_list = df["ibia"].tolist()
wp12_list = df["wp12"].tolist()
lp12_list = df["lp12"].tolist()
ln4_list = df["ln4"].tolist()


def generate_spfile():
    cir_dir = os.path.join(SCRIPT_DIR, "cir_file")
    src_dir = os.path.join(PROJECT_DIR, "src")
    for i in range(len(df)):
        # upload values for parameters
        wn1 = wn1_list[i]
        wn2 = wn2_list[i]
        wn3 = wn3_list[i]
        wn4 = wn4_list[i]
        wn6 = wn6_list[i]
        wp8 = wp8_list[i]
        wp9 = wp9_list[i]
        wp11 = wp11_list[i]
        wp12 = wp12_list[i]
        lp12 = lp12_list[i]
        ln4 = ln4_list[i]
        ib_value = ib_list[i]

        # Map transistor number to width value
        width_map = {
            "1": wn1, "2": wn2, "3": wn3,
            "4": wn4, "5": wn4,
            "6": wn6, "7": wn6,
            "8": wp8,
            "9": wp9, "10": wp9,  # m10 handled separately
            "11": wp11, "14": wp11,  # m14 handled separately
            "12": wp12, "13": wp12,
        }

        # Map transistor number to length value
        length_map = {
            "4": ln4, "5": ln4,
            "12": lp12, "13": lp12,
        }

        k = 0
        for filename in file_list:
            with open(os.path.join(cir_dir, filename), "r") as f:
                lines = f.readlines()

            with open(os.path.join(src_dir, folder_list[k], "input", f"{filename[:-3]}_{i}.sp"), "w") as fwrite:
                for line in lines:
                    if line.startswith("m"):  # store parameters
                        splited_line = line.split()
                        mosfet_num = splited_line[0][1:]  # extract number after 'm'
                        new_line = []

                        for item in splited_line:
                            if item.startswith("w="):
                                if mosfet_num in width_map:
                                    item = f"w={float(width_map[mosfet_num]) * 1e-6:.4e}"
                            elif item.startswith("l=") and mosfet_num in length_map:
                                item = f"l={float(length_map[mosfet_num]) * 1e-6:.4e}"
                            new_line.append(item)
                        fwrite.write(" ".join(new_line) + "\n")

                    elif line.startswith("Ibias"):
                        fwrite.write(f"Ibias {line.split()[1]} {line.split()[2]} {format_number(ib_value * 1e-6)}\n")
                    else:
                        fwrite.write(line)
            k += 1
            print(k)

def generate_spfile_knowledge(num_start, num_to_generate, mlist):
    cir_dir = os.path.join(SCRIPT_DIR, "cir_file")
    src_dir = os.path.join(PROJECT_DIR, "src")
    for i in range(int(num_start), int(num_to_generate)):

        wn1 = wn1_list[i]
        wn2 = wn2_list[i]
        wn3 = wn3_list[i]
        wn4 = wn4_list[i]
        wn6 = wn6_list[i]
        wp8 = wp8_list[i]
        wp9 = wp9_list[i]
        wp11 = wp11_list[i]
        wp12 = wp12_list[i]
        lp12 = lp12_list[i]
        ln4 = ln4_list[i]
        ib_value = ib_list[i]

        # Map transistor number to width value
        width_map = {
            "1": wn1, "2": wn2, "3": wn3,
            "4": wn4, "5": wn4,
            "6": wn6, "7": wn6,
            "8": wp8,
            "9": wp9, "10": wp9,
            "11": wp11, "14": wp11,
            "12": wp12, "13": wp12,
        }

        # Map transistor number to length value
        length_map = {
            "4": ln4, "5": ln4,
            "12": lp12, "13": lp12,
        }

        k = 0
        for filename in file_list:
            fcontent = open(os.path.join(cir_dir, filename), "r").readlines()
            fwrite = open(os.path.join(src_dir, folder_list[k], "input", f"{filename[:-3]}_{i}.sp"), "w")

            for line in fcontent:
                if line.startswith("m"):
                    splited_line = line.split()
                    mosfet_num = splited_line[0][1:]  # extract number after 'm'
                    new_line = ""

                    for item in splited_line:
                        if item.startswith("w="):
                            if mosfet_num in width_map:
                                item = f"w={float(width_map[mosfet_num]) * 1e-6:.4e}"
                        elif item.startswith("l=") and mosfet_num in length_map:
                            item = f"l={float(length_map[mosfet_num]) * 1e-6:.4e}"
                        new_line += item + " "

                    fwrite.write(new_line.strip() + "\n")
                elif line.startswith("Ibias"):
                    fwrite.write(f"Ibias {line.split()[1]} {line.split()[2]} {format_number(ib_value * 1e-6)}\n")
                else:
                    fwrite.write(line)

            fwrite.close()
            k += 1


def generate_sp(spnum, df):
    num_rows = len(df)  # Number of rows

    for i in range(num_rows):
        row = df.iloc[i]
        mos_values = [row["ibia"], row["wn1"], row["wn2"], row["wn3"],
                      row["wn4"], row["ln4"], row["wn6"], row["wp8"], row["wp9"],
                      row["wp11"], row["wp12"], row["lp12"]]

        # Generate netlist
        generate_spfile_knowledge(i * spnum, (i + 1) * spnum, mos_values)


if __name__ == "__main__":
    generate_sp(1, df)
