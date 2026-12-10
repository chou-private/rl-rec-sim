#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 4 || $# -gt 6 ]]; then
  echo 'Usage: bash scripts/run_yahoo_e2.sh smoke|preflight|run EM_ROOT BASE_RL_ROOT OUTPUT [cpu|cuda] [alpha=4]' >&2
  exit 2
fi
mode=$1
em_root=$2
base_root=$3
output=$4
device=${5:-cuda}
alpha=${6:-4}
python_bin=${PYTHON:-python}
export PYTHONDONTWRITEBYTECODE=1
if [[ -e "$output" ]]; then echo "Refusing to overwrite existing output: $output" >&2; exit 2; fi
case "$mode" in
 smoke)
  "$python_bin" -m unittest discover -s tests -p test_yahoo_e2.py -v
  "$python_bin" -m unittest discover -s tests -p test_yahoo_habits.py -v
  # Separate tiny original run; never modify or retrain BASE_RL_ROOT.
  "$python_bin" -u -m experiments.yahoo_habits.rl --em-root "$em_root" \
    --output "$output/source_smoke" --device "$device" --smoke --seeds 2022 \
    --epochs 2 --steps 100 --warmup 20 --batch 16 --hidden 16 --capacity 500 --eval-repeats 2
  "$python_bin" -u -m experiments.yahoo_e2.run --em-root "$em_root" --base-root "$output/source_smoke" \
    --output "$output/supplement" --device "$device" --smoke --alpha "$alpha"
  ;;
 preflight)
  "$python_bin" -u -m experiments.yahoo_e2.run --em-root "$em_root" --base-root "$base_root" \
    --output "$output" --device "$device" --alpha "$alpha" --preflight-only
  ;;
 run)
  "$python_bin" -u -m experiments.yahoo_e2.run --em-root "$em_root" --base-root "$base_root" \
    --output "$output" --device "$device" --alpha "$alpha"
  ;;
 *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
