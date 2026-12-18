import os
import subprocess
import multiprocessing

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

# All 7 simulation folders (must match dataset_generation_miller_ota.py configs)
folder_list = ["acdc", "phase", "cmrr", "psrr", "power"]


def run_simulation(args):
    sp_path, log_path = args
    result = subprocess.run(
        ["ngspice", "-b", "-o", log_path, sp_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return sp_path, result.returncode


def running_ng(num_workers=None):
    if num_workers is None:
        num_workers = max(1, multiprocessing.cpu_count() - 1)

    src_dir = os.path.join(PROJECT_DIR, "src")

    tasks = []
    for folder in folder_list:
        input_dir = os.path.join(src_dir, folder, "input")
        if not os.path.isdir(input_dir):
            print(f"Warning: {input_dir} does not exist, skipping.")
            continue
        output_dir = os.path.join(src_dir, folder, "output")
        for filename in sorted(os.listdir(input_dir)):
            if filename.endswith(".sp"):
                sp_path = os.path.join(input_dir, filename)
                log_path = os.path.join(output_dir, filename[:-3] + ".log")
                tasks.append((sp_path, log_path))

    total = len(tasks)
    if total == 0:
        print("No .sp files found. Run dataset_generation_miller_ota.py first.")
        return

    print(f"Running {total} simulations with {num_workers} workers...")

    errors = 0
    completed = 0
    with multiprocessing.Pool(processes=num_workers) as pool:
        for sp_path, returncode in pool.imap_unordered(run_simulation, tasks, chunksize=10):
            completed += 1
            if returncode != 0:
                errors += 1
            if completed % 1000 == 0 or completed == total:
                print(f"  {completed}/{total} done, {errors} errors")

    print(f"Finished. {total - errors}/{total} succeeded, {errors} failed.")


if __name__ == "__main__":
    running_ng()
