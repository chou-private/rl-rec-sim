#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 3 ]]; then
  echo 'Usage: bash scripts/run_yahoo_habits.sh smoke|analysis|preflight|rl EM_ROOT OUTPUT [cpu|cuda]' >&2
  exit 2
fi
mode=$1
em_root=$2
output=$3
device=${4:-cuda}
export PYTHONDONTWRITEBYTECODE=1
case "$mode" in
 smoke)
  if [[ -e "$output" ]]; then echo 'Output must not already exist' >&2; exit 2; fi
  python -m unittest discover -s tests -p test_yahoo_habits.py -v
  python -m unittest discover -s tests -p test_yahoo_selective.py -v
  python -u -m experiments.yahoo_habits.analyze --em-root "$em_root" --output "$output/analysis" --smoke \
    --seeds 2022 --shuffle-seeds 901 902 --bootstrap 30 --posterior-draws 50 --prediction-epochs 10 --patience 5
  python -u -m experiments.yahoo_habits.rl --em-root "$em_root" --output "$output/rl" --device "$device" --smoke \
    --seeds 2022 --epochs 2 --steps 100 --warmup 20 --batch 16 --hidden 16 --capacity 500 --eval-repeats 2
  python -m experiments.yahoo_habits.report "$output/analysis" --kind analysis
  python -m experiments.yahoo_habits.report "$output/rl" --kind rl
  python -m experiments.yahoo_habits.verify "$output/rl"
  ;;
 analysis)
  python -u -m experiments.yahoo_habits.analyze --em-root "$em_root" --output "$output"
  python -m experiments.yahoo_habits.report "$output" --kind analysis
  ;;
 preflight)
  python -u -m experiments.yahoo_habits.rl --em-root "$em_root" --output "$output" --device "$device" --preflight-only
  ;;
 rl)
  python -u -m experiments.yahoo_habits.rl --em-root "$em_root" --output "$output" --device "$device"
  python -m experiments.yahoo_habits.report "$output" --kind rl
  python -m experiments.yahoo_habits.verify "$output"
  ;;
 *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
