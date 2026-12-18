# Analog-Sizing-Dataset

SPICE-verified datasets, netlists and code for the inverse sizing of two CMOS operational amplifiers, released with the paper:

> M. Htiti, A. Lberni, B. Mejmaa, I. Akharraz and A. Ahaitouf, **"A Comparative Benchmark of WGAN-GP, LSTM-Based Regressors, and Kolmogorov–Arnold Networks for CMOS Operational Amplifier Sizing"**, *Chips* (MDPI), 2027.

| Circuit | Designs | Free sizing parameters | Sampling |
|---|---|---|---|
| Two-stage Miller OTA | 16,974 | 10 (14 stored, 4 tied) | 1,264 anchor designs, each perturbed 15 times by ±5% |
| Two-stage symmetrical OpAmp | 27,000 | 12 | Regular grid over the whole design space |

Every design was simulated with ngspice. Each row gives the transistor sizing and its six simulated specifications: DC gain, unity-gain bandwidth (UGBW), phase margin (PM), common-mode rejection ratio (CMRR), power-supply rejection ratio (PSRR) and power consumption.

## Contents

```
data/
  miller_ota.csv           Miller OTA dataset (16,974 rows)
  symmetrical_opamp.csv    symmetrical OpAmp dataset (27,000 rows)
code/
  pipeline/                experiment pipeline of the paper (training, SPICE evaluation, baselines, statistics, figures)
    data/                  the same datasets in NumPy format, train/validation/test splits, cleaning counts
  New_otaTest/             Miller OTA: SPICE netlists, evaluator, dataset-generation scripts
  OPAMP_F/                 symmetrical OpAmp: SPICE netlists, evaluator, dataset-generation scripts, grid table
```

## Data files

Specifications are identical in both files:

| Column | Unit | Description |
|---|---|---|
| `gain_dB` | dB | DC voltage gain |
| `ugbw_Hz` | Hz | unity-gain bandwidth |
| `pm_deg` | degree | phase margin |
| `cmrr_dB` | dB | common-mode rejection ratio |
| `psrr_dB` | dB | power-supply rejection ratio |
| `power_W` | W | power consumption |

`row` is the 0-based row number used by the split files (see below).

**Units of the NumPy files:** in `code/pipeline/data/miller_clean.npz` the Miller OTA parameters are in SI units (m, F, A), as the code expects. In `opamp_clean.npz` the OpAmp parameters are in µm and µA, as in the CSV file. All specifications use the units listed above in every file.

### `miller_ota.csv`

| Column | Unit | Description |
|---|---|---|
| `design_id` | — | index of the design in the original generation (netlist `ota_acdc_<design_id>.sp`) |
| `anchor_id` | — | anchor design the row was perturbed from (`design_id // 15`); 1,159 anchors remain after cleaning |
| `w1_um` … `w7_um`, `l1_um` … `l7_um` | µm | channel widths and lengths (devices 1, 2, 3, 4, 6, 7) |
| `cc_pF` | pF | compensation capacitor |
| `ibias_uA` | µA | bias current |

The parameters are stored as 14 values, but the dataset has 10 free parameters: during generation `w2 = w1`, `l2 = l1`, `w4 = w3` and `l4 = l3`.

Setup: supply 1.8 V, common-mode voltage 0.9 V, load capacitance 10 pF, typical corner. The transistors are modeled with a generic 180 nm BSIM3v3 (level 49) model library, which is not included (see [Transistor models](#transistor-models)).

Cleaning: 18,960 designs were simulated (1,264 anchors × 15). The 43 designs with a missing netlist and the 1,943 designs with PM ≤ 30° were removed.

### `symmetrical_opamp.csv`

| Column | Unit | Description |
|---|---|---|
| `design_id` | — | row index of the design in the original grid table (`code/OPAMP_F/csv/params_dataset_parsed.csv`) |
| `settling_time_s` | s | settling time (not used as a model input) |
| `offset_V` | V | systematic offset voltage from the nominal simulation (not used as a model input) |
| `filter_distance_d` | — | normalized distance used to filter the dataset (Equation (2) of the paper) |
| `ibias_uA` | µA | bias current |
| `wn1_um`, `wn2_um`, `wn3_um` | µm | widths of the bias transistors M1–M3 |
| `wn4_um`, `ln4_um` | µm | width and length shared by M4 and M5 |
| `wn6_um` | µm | width of the input pair M6/M7 |
| `wp8_um`, `wp9_um` | µm | width of M8, width shared by M9/M10 |
| `wp11_um` | µm | width shared by M11/M14 |
| `wp12_um`, `lp12_um` | µm | width and length shared by M12/M13 |

Setup: supply 1.2 V, common-mode voltage 0.7 V, load capacitance 10 pF, typical corner. The transistors are modeled with the PTM 45 nm metal-gate/high-k model card (BSIM4.5, level 54), which is not included (see [Transistor models](#transistor-models)).

Cleaning: the 27,999 grid designs were re-simulated with the netlists in this repository. The 604 designs whose output did not settle in the transient window were removed. The 395 remaining designs with the largest distance `d` (in practice, a large systematic offset) were then discarded.

**Row order:** the rows are sorted by increasing `d`. The models in the paper were trained on randomly shuffled mini-batches, so this order has no effect on the results. Shuffle the data if you use it for your own training.

## Splits

`code/pipeline/data/<circuit>_splits.json` contains the train/validation/test splits used in the paper. The structure is `{split: {seed: {"train", "val", "test", "eval"}}}`:

- **split:** `random`, or `grouped`, in which all perturbations of one anchor stay on the same side. The grouped split is the protocol for the Miller OTA. For the symmetrical OpAmp both splits coincide.
- **seed:** `0` to `4`.
- **indices:** 0-based values of the `row` column. Test is 10% of the data and validation is 10% of the rest. `eval` is the common subset of 500 test targets that were SPICE-verified for every model.

With a random split, each Miller OTA test design has near-duplicate perturbation siblings in the training set. Use the `grouped` split for a fair evaluation.

## Netlists

The Miller OTA netlists (`code/New_otaTest/cir_file/`) are templates: the evaluator fills the `{{w1}}`, `{{l1}}`, …, `{{cc}}` and `{{ib}}` fields in SI units. To fill them by hand from `miller_ota.csv`, append `u` to the widths, lengths and bias current and `p` to the capacitor (for example `{{w1}}` = `12.67u`, `{{cc}}` = `8.0627p`). The symmetrical OpAmp netlists (`code/OPAMP_F/data_preparation/cir_file/`) contain example sizes; the evaluator replaces the width and length of every transistor and the bias current, and keeps the multiplicity factors `m`.

## Transistor models

The model files are not redistributed. Place them as follows to run the simulations.

**Miller OTA (generic 180 nm BSIM3v3, level 49).** The netlists include `code/New_otaTest/tech_models/simple_mos/simple_mos.lib`. That is an ngspice library with `.lib tt`, `.lib ss` and `.lib ff` sections, each including `nmos1.scs` and `pmos1.scs`. Those two files are the NMOS and PMOS model cards of a generic 180 nm BSIM3v3 process design kit ("Generic PDK BSIM3V3", PDK Factory), available from the provider of that generic PDK. Only these original model files reproduce the dataset values.

**Symmetrical OpAmp (PTM 45 nm metal-gate/high-k, BSIM4.5, level 54).** Download the 45 nm metal-gate/high-k model card from the Predictive Technology Model website, https://ptm.asu.edu/, and save it as `code/OPAMP_F/data_preparation/tech_models/45nm_model.txt`. The netlists include it with a relative path.

## Reproducing the results

Requirements: Linux or WSL, Python 3.12 with `numpy`, `scipy`, `matplotlib` and `tensorflow`, and ngspice 42 on the PATH. Place the transistor models as described above.

```bash
cd code/pipeline
bash run_all.sh          # every step is resumable
```

The script starts from the cleaned datasets and splits provided in `code/pipeline/data/`. It trains the models, simulates every prediction, and computes the metrics, the differential-evolution baseline and the figures. `code/pipeline/README.md` describes each step.

`s00_check_dataset.py` and `s01_build_datasets.py`, which built the cleaned datasets, are included for reference. For the Miller OTA they need the raw per-design simulation files of the original generation, which are not in this repository because of their size.

## Citation

If you use this dataset or code, please cite the paper above.

## License

- **Datasets** (`data/`, `code/pipeline/data/`, and the OpAmp source tables in `code/OPAMP_F/`): [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). See [LICENSE-DATA](LICENSE-DATA).
- **Code**: [MIT License](LICENSE).

The transistor model files are not part of this repository and are not covered by these licenses.
