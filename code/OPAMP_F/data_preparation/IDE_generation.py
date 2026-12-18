import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

def IDE():
    base_dirs = ["acdc", "phase", "cmrr", "psrr", "settling_time", "power", "offset"]
    sub_dirs = {
        "acdc": ["input", "output", "acdc", "bp"],
        "phase": ["input", "output", "pm"],
        "cmrr": ["input", "output", "cmrr"],
        "psrr": ["input", "output", "psrr"],
        "settling_time": ["input", "output", "st"],
        "power": ["input", "output", "power"],
        "offset": ["input", "output", "offset"],
    }

    src_dir = os.path.join(PROJECT_DIR, "src")
    os.makedirs(src_dir, exist_ok=True)

    for base in base_dirs:
        for sub in sub_dirs[base]:
            os.makedirs(os.path.join(src_dir, base, sub), exist_ok=True)

if __name__ == "__main__":
    IDE()
