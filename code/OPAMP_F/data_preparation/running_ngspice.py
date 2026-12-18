import os
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

folder_list = ["acdc", "cmrr", "psrr", "phase", "settling_time", "power", "offset"]

def runing_ng():
    src_dir = os.path.join(PROJECT_DIR, "src")
    i=1
    for i in range(len(folder_list)):
    # for i in range(1):
        input_dir = os.path.join(src_dir, folder_list[i], "input")
        file_list = os.listdir(input_dir)
        for filename in file_list:
            if filename[-2:] == "sp":
                path = os.path.join(input_dir, filename)
                output_path = os.path.join(src_dir, folder_list[i], "output", filename[:-3])
                print(path)
                os.system("ngspice -b -o %s.log %s"%(output_path, path))

if __name__ == "__main__":
    runing_ng()
