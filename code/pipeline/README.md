# Experiment pipeline

Scripts of the experiments in the paper: splits, training, SPICE evaluation, learning-free references, optimization baseline, statistics and figures.

- **Reads:** `data/` (cleaned datasets and splits, provided), and the netlists and evaluators in `../New_otaTest` (Miller OTA) and `../OPAMP_F` (symmetrical OpAmp).
- **Writes:** `runs/`, `results/` and `figures/` in this folder.

## Quick start

Requirements: Linux or WSL, Python 3.12 with `numpy`, `scipy`, `matplotlib` and `tensorflow` (tested with TF 2.21), and ngspice 42 on the PATH. Put the transistor models in place first (see "Transistor models" in the top-level README).

```bash
bash run_all.sh            # everything, one run at a time
bash run_parallel.sh 3 6   # same experiments, 3 GPU and 6 CPU training jobs at a time
```

Both scripts start from the provided datasets and splits. They are resumable: finished runs and simulations are skipped.

## Steps

| Step | Script | Output |
|---|---|---|
| Splits | `s02_make_splits.py` | random and anchor-grouped splits for seeds 0–4 (provided in `data/`): 10% test, 10% of the rest for validation, and a common subset of 500 test targets per seed |
| Training | `s03_train.py --circuit C --split S --seed N --model M` | `runs/C/S/sN/M/pred_params.csv`, one row per target; with `--gan-k 10` also `pred_params_k1..k9.csv` |
| SPICE evaluation | `s04_simulate.py --workers 12` | `sim_specs*.csv` next to each prediction file |
| Learning-free references | `s05_baselines.py` | 1-NN lookup and random design (no SPICE needed: they return designs that are already simulated) |
| Metrics and statistics | `s06_evaluate.py` | `results/report_<circuit>.md`, `results/metrics_<circuit>.json` |
| Optimization baseline | `s07_optimizer_baseline.py` | differential evolution with up to 1000 simulations per target, on 50 targets |
| Figures | `s08_figures.py`, `s09_distance_hist.py`, `s10_design_space_fig.py` | `figures/` |

Models (`--model`):

| Name | Model in the paper |
|---|---|
| `gan` | WGAN-GP |
| `lstm` | LSTM-based regressor (`--ordered`: training on distance-ordered, unshuffled data) |
| `kan` | KAN (B-spline) |
| `kan_add` | additive-branch MLP ensemble |
| `mlp` | MLP baseline |
| `lstm_T1`, `dense_eq` | ablations: T = 1, and dense layers instead of the LSTM |

### Steps that need the raw simulation files

`s00_check_dataset.py` (re-simulates stored designs and compares them with the dataset) and `s01_build_datasets.py` (builds the cleaned datasets) were used to prepare `data/`. For the Miller OTA they read the raw per-design simulation files, which are not in this repository. `run_all.sh` and `run_parallel.sh` do not call them.

## Cost

Measured on one workstation: about 17 s per epoch for the symmetrical OpAmp LSTM on CPU (up to 600 epochs with early stopping), about 6 s per epoch for the Miller OTA WGAN-GP (400 epochs) and 1–5 s per epoch for the other models. The full study trains 3 circuit/split combinations × 5 seeds × 8 models and simulates about 130,000 predicted designs, plus up to 100,000 simulations for the optimization baseline.

## Notes

- The Miller OTA models learn the 10 free parameters (w2 = w1, l2 = l1, w4 = w3, l4 = l3). `pred_params.csv` always holds the full 14-parameter (Miller OTA, SI units) or 12-parameter (OpAmp, µm and µA) vector.
- Failed or unconverged simulations count as failing every specification.
- Training is seeded with `keras.utils.set_random_seed(seed)`.
