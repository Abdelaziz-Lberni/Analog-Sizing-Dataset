#!/usr/bin/env bash
# Full experiment pipeline of the paper. Run from this folder on Linux (or WSL) with ngspice on the PATH
# and the transistor models in place.
#
# Every step is resumable: finished runs / simulations are skipped when re-launched.
set -euo pipefail

SEEDS="0 1 2 3 4"
MODELS="gan lstm mlp kan_add kan"          # main comparison
ABLATIONS="lstm_T1 dense_eq"               # ablations of the LSTM-based model
GAN_K=10                                   # best-of-k sampling for the WGAN-GP
WORKERS=$(( $(nproc) - 1 ))

# (circuit split) combinations: the Miller grouped split is the leakage-free protocol; the Miller
# random split measures the leakage; the OpAmp has no perturbation siblings, so its
# grouped split is equivalent to the random one and is skipped.
COMBOS=("miller grouped" "miller random" "opamp random")

# The transistor models are not redistributed: see the top-level README.
for f in ../New_otaTest/tech_models/simple_mos/simple_mos.lib ../OPAMP_F/data_preparation/tech_models/45nm_model.txt; do
  [ -f "$f" ] || { echo "Missing transistor model: $f (see 'Transistor models' in the top-level README)"; exit 1; }
done

# The cleaned datasets and the splits are provided in data/. Steps s00 and s01 rebuild them from the raw simulation
# files of the original generation and are therefore not run here.
[ -f data/miller_splits.json ] && [ -f data/opamp_splits.json ] || python s02_make_splits.py --seeds $SEEDS --test-frac 0.10 --n-eval 500
python s05_baselines.py

for combo in "${COMBOS[@]}"; do
  set -- $combo; C=$1; S=$2
  for seed in $SEEDS; do
    for m in $MODELS $ABLATIONS; do
      extra=""; [ "$m" = "gan" ] && extra="--gan-k $GAN_K"
      python s03_train.py --circuit $C --split $S --seed $seed --model $m $extra
    done
    python s03_train.py --circuit $C --split $S --seed $seed --model lstm --ordered   # ordering ablation
  done
done

python s04_simulate.py --workers $WORKERS
python s06_evaluate.py
python s08_figures.py --split-miller grouped --split-opamp random --seed 0

# simulation-in-the-loop optimiser baseline on 50 targets of seed 0
python s07_optimizer_baseline.py --circuit miller --split grouped --seed 0 --n-targets 50 --budget 1000 --workers $WORKERS
python s07_optimizer_baseline.py --circuit opamp  --split random  --seed 0 --n-targets 50 --budget 1000 --workers $WORKERS
