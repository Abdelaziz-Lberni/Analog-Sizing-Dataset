#!/usr/bin/env bash
# Same experiments as run_all.sh, but trains several models at the same time (GPU or CPU).
# Finished runs are skipped, so this can be (re)started at any time.
#
#   source <your-venv>/bin/activate     # venv with tensorflow[and-cuda]
#   nohup bash run_parallel.sh 3 6 > run_parallel.log 2>&1 &   # 3 GPU jobs, 6 CPU jobs
set -uo pipefail
JOBS=${1:-4}                               # models trained at the same time
SEEDS="0 1 2 3 4"
GAN_K=10
WORKERS=$(( $(nproc) - 1 ))
COMBOS=("opamp random" "miller grouped" "miller random")
export TF_FORCE_GPU_ALLOW_GROWTH=true     # share the GPU memory between parallel jobs
export TF_CPP_MIN_LOG_LEVEL=2
export PYTHONUNBUFFERED=1
mkdir -p logs

# The transistor models are not redistributed: see the top-level README.
for f in ../New_otaTest/tech_models/simple_mos/simple_mos.lib ../OPAMP_F/data_preparation/tech_models/45nm_model.txt; do
  [ -f "$f" ] || { echo "Missing transistor model: $f (see 'Transistor models' in the top-level README)"; exit 1; }
done

# The cleaned datasets and the splits are provided in data/.
[ -f data/miller_splits.json ] && [ -f data/opamp_splits.json ] || python s02_make_splits.py --seeds $SEEDS --test-frac 0.10 --n-eval 500
python s05_baselines.py

# Measured on the RTX 2000 Ada: the LSTM models are ~3.4x faster on the GPU, but the WGAN-GP and the
# small dense models are faster on the CPU (many tiny steps). Two pools therefore run concurrently:
#   GPU pool : lstm, lstm --ordered, lstm_T1, dense_eq       ($JOBS at a time on the shared GPU)
#   CPU pool : gan, kan, kan_add, mlp (GPU hidden, 4 threads each, $CPU_JOBS at a time)
CPU_JOBS=${2:-6}
gpu_list=$(mktemp); cpu_list=$(mktemp)
add_jobs() {   # $1 = list file, rest = model specs
  local f=$1; shift
  for model in "$@"; do
    for combo in "${COMBOS[@]}"; do
      set -- $combo
      for seed in $SEEDS; do echo "--circuit $1 --split $2 --seed $seed --model $model" >> "$f"; done
    done
  done
}
add_jobs "$gpu_list" "lstm" "lstm --ordered" "lstm_T1" "dense_eq"
add_jobs "$cpu_list" "gan --gan-k $GAN_K" "kan" "kan_add" "mlp"
echo "GPU pool: $(wc -l < "$gpu_list") jobs x$JOBS | CPU pool: $(wc -l < "$cpu_list") jobs x$CPU_JOBS"

run_job() {
  name=$(echo "$*" | tr ' ' '_' | tr -d '-')
  python s03_train.py $* > "logs/$name.log" 2>&1 && echo "$(date +%T) OK   $*" || echo "$(date +%T) FAIL $*  (see logs/$name.log)"
}
export -f run_job
xargs -P "$JOBS" -I{} bash -c 'run_job {}' < "$gpu_list" &
( export CUDA_VISIBLE_DEVICES="" TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2
  xargs -P "$CPU_JOBS" -I{} bash -c 'run_job {}' < "$cpu_list" ) &
wait
rm -f "$gpu_list" "$cpu_list"

python s04_simulate.py --workers $WORKERS
python s06_evaluate.py
python s08_figures.py --split-miller grouped --split-opamp random --seed 0
python s07_optimizer_baseline.py --circuit miller --split grouped --seed 0 --n-targets 50 --budget 1000 --workers $WORKERS
python s07_optimizer_baseline.py --circuit opamp  --split random  --seed 0 --n-targets 50 --budget 1000 --workers $WORKERS
python s06_evaluate.py
echo "ALL DONE"
