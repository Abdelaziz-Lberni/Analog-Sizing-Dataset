import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)


def main():
    #subprocess.run([sys.executable, os.path.join(SCRIPT_DIR, "IDE_generation.py")])
    #subprocess.run([sys.executable, os.path.join(SCRIPT_DIR, "dataset_generation_sym_opamp.py")])
    #subprocess.run([sys.executable, os.path.join(SCRIPT_DIR, "running_ngspice.py")])
    subprocess.run([sys.executable, os.path.join(SCRIPT_DIR, "get_data0.py")])
    subprocess.run([sys.executable, os.path.join(SCRIPT_DIR, "generate_datasets.py")])


if __name__ == "__main__":
    main()
