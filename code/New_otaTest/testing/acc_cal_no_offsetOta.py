import numpy as np
import matplotlib.pyplot as plt
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)  # project/
CHECK_DIR = os.path.join(PROJECT_DIR, "check")
CSV_PLOT_DIR = os.path.join(PROJECT_DIR, "csv_plot")
CSV_TEST_DIR = os.path.join(PROJECT_DIR, "csv_test")

def read_csv_column(file_path, col_idx=None, scale=1.0):
    """
        Read a CSV file robustly and return a NumPy array of numbers.
    """
    import ast, re
    def parse_line_to_floats(s):
        s = s.strip()
        if not s:
            return None
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            s = s[1:-1].strip()
        if (s.startswith('[') and s.endswith(']')) or (s.startswith('(') and s.endswith(')')):
            try:
                val = ast.literal_eval(s)
                if isinstance(val, (list, tuple)):
                    return [float(x) for x in val]
                else:
                    return [float(val)]
            except Exception:
                pass
        try:
            return [float(tok) for tok in s.split(',') if tok.strip() != '']
        except Exception:
            nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
            return [float(n) for n in nums]

    data = []
    with open(file_path, "r") as f:
        for line in f:
            vals = parse_line_to_floats(line)
            if vals is None:
                continue
            if col_idx is not None:
                if col_idx < 0 or col_idx >= len(vals):
                    continue
                data.append(vals[col_idx] * scale)
            else:
                data.append(vals)
    return np.array(data)

'''def calculate_relative_errors(pred, truth):

    #col_range = truth
    #denom = truth
    errors = np.abs(pred - truth) / (truth )
    mean_error = np.mean(errors, axis=0)
    coverage = 1.0 - mean_error
    return errors, coverage
'''
def calculate_relative_errors(pred, truth):
    """Compute relative errors for each column and return per-sample errors and coverage.
    Uses per-column normalizations to avoid division by near-zero values.
    
    Special handling for Power column (index 5):
    - If pred < truth: accepted (error = 0, treated as pred == truth)
    - If pred >= truth: calculate normal relative error and add to cumulative error
    """
    # Initialize errors array
    errors = np.zeros_like(pred, dtype=float)
    

    
    # Calculate base relative errors for all columns
    errors = np.abs(pred - truth) / truth
    
    # Special handling for Power column (index 5)
    if pred.shape[1] > 5:
        # Create mask for samples where pred < truth (accepted cases)
        power_accepted_mask = pred[:, 5] < truth[:, 5]
        
        # For accepted cases (pred < truth), set error to 0 (treat as pred == truth)
        errors[power_accepted_mask, 5] = 0.0
        
        # For non-accepted cases (pred >= truth), keep the calculated error
        # (already in errors array, no change needed)
    
    # Calculate mean error per column (cumulative error metric)
    mean_error = np.mean(errors, axis=0)
    
    # Calculate coverage
    coverage = 1.0 - mean_error
    
    return errors, coverage

def acc_cal():
    plt_font_size = 17

    out_dir = os.path.join(PROJECT_DIR, "spice_figure_no_offset")
    os.makedirs(out_dir, exist_ok=True)

    # Sync ground-truth files from csv_test/ (always authoritative)
    import shutil
    os.makedirs(CSV_PLOT_DIR, exist_ok=True)
    for fname, src_dir in [("norm_dataset.csv", CSV_TEST_DIR),
                            ("params_dataset.csv", CSV_TEST_DIR)]:
        src = os.path.join(src_dir, fname)
        dst = os.path.join(CSV_PLOT_DIR, fname)
        if os.path.exists(src):
            shutil.copy2(src, dst)

   
    KEEP_COLS = [0, 1, 2, 3, 4, 5] 

    gan_pred_full = read_csv_column(os.path.join(CSV_PLOT_DIR, "norm_out_gan.csv"))
    rnn_pred_full = read_csv_column(os.path.join(CSV_PLOT_DIR, "norm_out_rnn.csv"))

    kan_pred_path_plot = os.path.join(CSV_PLOT_DIR, "norm_out_kan.csv")
    kan_pred_path_check = os.path.join(CHECK_DIR, "KAN_tst", "norm_out_kan.csv")
    if os.path.exists(kan_pred_path_plot):
        kan_pred_full = read_csv_column(kan_pred_path_plot)
    elif os.path.exists(kan_pred_path_check):
        kan_pred_full = read_csv_column(kan_pred_path_check)
    else:
        kan_pred_full = None

    pykan_pred_path_plot = os.path.join(CSV_PLOT_DIR, "norm_out_kan_pykan.csv")
    pykan_pred_path_check = os.path.join(CHECK_DIR, "KAN_pykan_tst", "norm_out_kan_pykan.csv")
    if os.path.exists(pykan_pred_path_plot):
        pykan_pred_full = read_csv_column(pykan_pred_path_plot)
    elif os.path.exists(pykan_pred_path_check):
        pykan_pred_full = read_csv_column(pykan_pred_path_check)
    else:
        pykan_pred_full = None

    mlp_pred_path_plot = os.path.join(CSV_PLOT_DIR, "norm_out_mlp.csv")
    mlp_pred_path_check = os.path.join(CHECK_DIR, "MLP_tst", "norm_out_mlp.csv")
    if os.path.exists(mlp_pred_path_plot):
        mlp_pred_full = read_csv_column(mlp_pred_path_plot)
    elif os.path.exists(mlp_pred_path_check):
        mlp_pred_full = read_csv_column(mlp_pred_path_check)
    else:
        mlp_pred_full = None

    truth_full = read_csv_column(os.path.join(CSV_PLOT_DIR, "norm_dataset.csv"))

    # Select columns 
    gan_pred  = gan_pred_full[:, KEEP_COLS]
    rnn_pred  = rnn_pred_full[:, KEEP_COLS]
    kan_pred  = kan_pred_full[:, KEEP_COLS]  if kan_pred_full  is not None else None
    pykan_pred = pykan_pred_full[:, KEEP_COLS] if pykan_pred_full is not None else None
    mlp_pred  = mlp_pred_full[:, KEEP_COLS]  if mlp_pred_full  is not None else None
    truth = truth_full[:, KEEP_COLS]

    real_wn4 = read_csv_column(os.path.join(CSV_PLOT_DIR, "params_dataset.csv"), col_idx=4)

    metrics = ["Gain", "UGBW", "PM", "CMRR","PSRR",  "Power"]
    #metrics = ["ADC", "GBW", "PM", "CMRR", "PSRR"]
    # Compute errors
    gan_err,   gan_cov   = calculate_relative_errors(gan_pred, truth)
    rnn_err,   rnn_cov   = calculate_relative_errors(rnn_pred, truth)
    kan_err,   kan_cov   = (calculate_relative_errors(kan_pred,   truth) if kan_pred   is not None else (None, None))
    pykan_err, pykan_cov = (calculate_relative_errors(pykan_pred, truth) if pykan_pred is not None else (None, None))
    mlp_err,   mlp_cov   = (calculate_relative_errors(mlp_pred,   truth) if mlp_pred   is not None else (None, None))

    print("=== Coverage  ===")
    print("WGAN-GP Coverage:", gan_cov, "Mean:", np.mean(gan_cov))
    print("RNN Coverage:", rnn_cov, "Mean:", np.mean(rnn_cov))
    if kan_cov is not None:
        print("KAN Coverage:", kan_cov, "Mean:", np.mean(kan_cov))
    if pykan_cov is not None:
        print("KAN-pykan Coverage:", pykan_cov, "Mean:", np.mean(pykan_cov))
    if mlp_cov is not None:
        print("MLP Coverage:", mlp_cov, "Mean:", np.mean(mlp_cov))

    # Within-X% accuracy: % of samples with relative error < threshold
    thresholds = [0.05, 0.10, 0.20]  # 5%, 10%, 20%

    def within_x_accuracy(errors, thresholds):
        """For each threshold, compute % of samples within that relative error per metric."""
        results = {}
        for t in thresholds:
            pct = np.mean(errors < t, axis=0) * 100.0  # per-metric percentage
            results[t] = pct
        return results

    print("\n=== Within-X% Accuracy (per metric) ===")
    print(f"{'Model':<12} {'Threshold':<12} " + " ".join(f"{m:<8}" for m in metrics) + " Mean")
    print("-" * (12 + 12 + 9 * len(metrics) + 6))

    all_models_acc = {}
    for name, err in [("WGAN-GP", gan_err), ("RNN", rnn_err), ("KAN", kan_err), ("KAN-pykan", pykan_err), ("MLP", mlp_err)]:
        if err is None:
            continue
        acc = within_x_accuracy(err, thresholds)
        all_models_acc[name] = acc
        for t in thresholds:
            pct = acc[t]
            mean_pct = np.mean(pct)
            print(f"{name:<12} <{int(t*100):>2}%       " + " ".join(f"{p:>7.1f}%" for p in pct) + f" {mean_pct:>5.1f}%")
        print()

    # --- Save results to markdown ---
    md_path = os.path.join(out_dir, "results.md")
    with open(md_path, "w") as f:
        f.write("# Coverage Results (without Offset & Settling Time)\n\n")

        # Coverage table
        f.write("## Coverage (1 − mean relative error)\n\n")
        header = "| Model | " + " | ".join(metrics) + " | Mean |\n"
        sep    = "|-------|" + "|".join(["-------"] * len(metrics)) + "|-------|\n"
        f.write(header)
        f.write(sep)
        for name, cov in [("WGAN-GP", gan_cov), ("RNN", rnn_cov),
                           ("KAN", kan_cov), ("KAN-pykan", pykan_cov), ("MLP", mlp_cov)]:
            if cov is None:
                continue
            vals = " | ".join(f"{v*100:.1f}%" for v in cov)
            f.write(f"| {name} | {vals} | {np.mean(cov)*100:.1f}% |\n")

        # Within-X% tables
        for t in thresholds:
            f.write(f"\n## Within-{int(t*100)}% Accuracy\n\n")
            f.write("| Model | " + " | ".join(metrics) + " | Mean |\n")
            f.write("|-------|" + "|".join(["-------"] * len(metrics)) + "|-------|\n")
            for name, acc in all_models_acc.items():
                pct = acc[t]
                vals = " | ".join(f"{p:.1f}%" for p in pct)
                f.write(f"| {name} | {vals} | {np.mean(pct):.1f}% |\n")

    print(f"\nResults saved to: {md_path}")

    # Bar chart: Within-X% accuracy comparison across models
    model_names = list(all_models_acc.keys())
    x_bar = np.arange(len(metrics))
    width = 0.8 / len(model_names)
    colors = {"WGAN-GP": "#2196F3", "RNN": "#FF9800", "KAN": "#9C27B0", "KAN-pykan": "#4CAF50", "MLP": "#F44336"}

    for t in thresholds:
        fig, ax = plt.subplots(figsize=(10, 5))
        for j, name in enumerate(model_names):
            pct = all_models_acc[name][t]
            bars = ax.bar(x_bar + j * width, pct, width, label=name, color=colors.get(name, None), alpha=0.85)
            for bar, val in zip(bars, pct):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                        f"{val:.0f}%", ha='center', va='bottom', fontsize=10)
        ax.set_xlabel("Metric", fontsize=plt_font_size)
        ax.set_ylabel(f"% Samples Within {int(t*100)}% Error", fontsize=plt_font_size)
        ax.set_title(f"Within-{int(t*100)}% Accuracy Comparison", fontsize=plt_font_size)
        ax.set_xticks(x_bar + width * (len(model_names) - 1) / 2)
        ax.set_xticklabels(metrics, fontsize=14)
        ax.set_ylim(0, 110)
        ax.legend(fontsize=14)
        ax.grid(axis='y', linestyle='--', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"Within_{int(t*100)}pct_accuracy_ota.pdf"), dpi=300, bbox_inches="tight")
        plt.close()

    num_samples = len(truth)
    num_sets = 5
    set_size = max(1, num_samples // num_sets)
    x_sets = np.arange(1, num_sets + 1)

    # Plot relative error curves
    err_panels = [("wgan-gp", gan_err), ("RNN", rnn_err)]
    if kan_err is not None:
        err_panels.append(("KAN", kan_err))
    if pykan_err is not None:
        err_panels.append(("KAN-pykan", pykan_err))
    if mlp_err is not None:
        err_panels.append(("MLP", mlp_err))
    # Plot relative error curves all in one figure (3 rows, 2 columns)
    plt.figure(figsize=(15, 12))
    for i, metric in enumerate(metrics):
        plt.subplot(3, 2, i + 1)
        for title, err in err_panels:
            err_set = [np.mean(err[k*set_size:min((k+1)*set_size, num_samples), i]) for k in range(num_sets)]
            err_std = [np.std(err[k*set_size:min((k+1)*set_size, num_samples), i]) for k in range(num_sets)]
            
            plt.errorbar(x_sets, err_set, yerr=err_std, marker='o', label=title, alpha=0.7, capsize=4)
            
        plt.title(f"Relative Error Curve - {metric}", fontsize=plt_font_size)
        plt.xlabel("Set ID", fontsize=plt_font_size)
        plt.ylabel("Mean Relative Error", fontsize=plt_font_size)
        plt.legend(fontsize=10)
        plt.xticks(x_sets, fontsize=12)
        plt.yticks(fontsize=12)
        plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Relative_Error_Curve_ota.pdf"), dpi=300, bbox_inches="tight")
    plt.close()

    # Plot accuracy curves (1 - relative error) all in one figure (3 rows, 2 columns)
    plt.figure(figsize=(15, 12))
    for i, metric in enumerate(metrics):
        plt.subplot(3, 2, i + 1)
        for title, err in err_panels:
            acc = 1.0 - err
            acc_set = [np.mean(acc[k*set_size:min((k+1)*set_size, num_samples), i]) for k in range(num_sets)]
            acc_std = [np.std(acc[k*set_size:min((k+1)*set_size, num_samples), i]) for k in range(num_sets)]
            
            plt.errorbar(x_sets, acc_set, yerr=acc_std, marker='o', label=title, alpha=0.7, capsize=4)
            
        plt.title(f"Accuracy Curve - {metric}", fontsize=plt_font_size)
        plt.xlabel("Set ID", fontsize=plt_font_size)
        plt.ylabel("Mean Accuracy", fontsize=plt_font_size)
        plt.legend(fontsize=10)
        plt.xticks(x_sets, fontsize=12)
        plt.yticks(fontsize=12)
        plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Accuracy_Curve_ota.pdf"), dpi=300, bbox_inches="tight")
    plt.close()

    # Plot comparison between predictions and ground truth for each metric
    x = np.arange(len(truth))
    pred_panels = [("WGAN-GP", gan_pred), ("RNN", rnn_pred)]
    if kan_pred is not None:
        pred_panels.append(("KAN", kan_pred))
    if pykan_pred is not None:
        pred_panels.append(("KAN-pykan", pykan_pred))
    if mlp_pred is not None:
        pred_panels.append(("MLP", mlp_pred))
    ncols2 = len(pred_panels)
    for i, metric in enumerate(metrics):
        plt.figure(figsize=(6*ncols2, 4))
        for j, (name, pred) in enumerate(pred_panels, start=1):
            plt.subplot(1, ncols2, j)
            plt.scatter(x, truth[:, i], marker="^", c="r", s=50, label="ground truth")
            plt.scatter(x, pred[:, i], marker="s", c="b", s=15, label="prediction", alpha=0.7)
            plt.title(f"{name} {metric}", fontsize=plt_font_size)
            plt.xlabel("Test ID", fontsize=plt_font_size)
            plt.ylabel(metric, fontsize=plt_font_size)
            plt.legend(fontsize=plt_font_size)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{metric}_ota.pdf"), dpi=300, bbox_inches="tight")
        plt.close()

    # Plot size comparison (wn4 / M4)
    x2 = np.arange(len(real_wn4))

    def try_read_m4_col(path):
        if not os.path.exists(path):
            print(f"Info: prediction file not found, skipping: {path}")
            return None
        try:
            with open(path, "r") as f:
                for line in f:
                    if line.strip():
                        parts = line.split(',')
                        break
            if len(parts) == 10:
                # 10-param: w1, w3, w6, w7, l1, l3, l6, l7, cc, ib (w6 is index 2)
                return read_csv_column(path, col_idx=2)
            else:
                # 14-param: w1, w2, w3, w4, w6, w7, l1, l2, l3, l4, l6, l7, cc, ib (w6 is index 4)
                return read_csv_column(path, col_idx=4)
        except Exception as e:
            print(f"Warning: failed to read {path}: {e}")
            return None

    pred_sources = {
        "WGAN-GP":    [os.path.join(CHECK_DIR, "GAN_tst",       "params_gan.csv"),        os.path.join(CSV_PLOT_DIR, "params_gan.csv")],
        "RNN":        [os.path.join(CHECK_DIR, "RNN_tst",       "params_rnn.csv"),        os.path.join(CSV_PLOT_DIR, "params_rnn.csv")],
        "KAN":        [os.path.join(CHECK_DIR, "KAN_tst",       "params_kan.csv"),        os.path.join(CSV_PLOT_DIR, "params_kan.csv")],
        #"KAN-pykan":  [os.path.join(CHECK_DIR, "KAN_pykan_tst", "params_kan_pykan.csv"),  os.path.join(CSV_PLOT_DIR, "params_kan_pykan.csv")],
        "MLP":        [os.path.join(CHECK_DIR, "MLP_tst",       "params_mlp.csv"),        os.path.join(CSV_PLOT_DIR, "params_mlp.csv")],
    }

    model_preds = {}
    for name, paths in pred_sources.items():
        pred = None
        for p in paths:
            pred = try_read_m4_col(p)
            if pred is not None:
                model_preds[name] = pred
                break

    if len(model_preds) == 0:
        print("No params prediction files found for any model. Skipping M4 size plot.")
    else:
        n_models = len(model_preds)
        ncols = 3 if n_models > 2 else n_models
        nrows = int(np.ceil(n_models / ncols))
        plt.figure(figsize=(6*ncols, 4*nrows))

        for idx, (name, pred_m4) in enumerate(model_preds.items(), start=1):
            n = min(len(pred_m4), len(real_wn4))
            if n == 0:
                continue
            rel_err = np.abs(pred_m4[:n] - real_wn4[:n]) / np.maximum(np.abs(real_wn4[:n]), 1e-12)
            coverage = 1.0 - np.mean(rel_err)
            rmse = np.sqrt(np.mean((pred_m4[:n] - real_wn4[:n])**2))
            print(f"{name} M4 (wn4): coverage={coverage:.4f}, RMSE={rmse:.6e}")

            ax = plt.subplot(nrows, ncols, idx)
            ax.scatter(x2[:n], pred_m4[:n], marker="^", c="r", s=20, label="prediction")
            ax.scatter(x2[:n], real_wn4[:n], marker="s", c="b", s=1, alpha=0.2, label="ground truth")
            ax.set_title(f"{name} SIZE (wn4/M4)", fontsize=plt_font_size)
            ax.set_xlabel("Test ID", fontsize=plt_font_size)
            ax.set_ylabel("wn4", fontsize=plt_font_size)
            ax.legend(fontsize=plt_font_size)
            ax.tick_params(axis='both', labelsize=plt_font_size)

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "M4 size_ota.pdf"), dpi=300, bbox_inches="tight")
        plt.close()

if __name__ == "__main__":
    acc_cal()
