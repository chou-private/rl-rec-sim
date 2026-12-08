#!/usr/bin/env bash
# Run from repository root, in the original NumPy/SciPy/PyTorch environment.
set -euo pipefail
if [[ $# -lt 3 ]]; then
  echo 'Usage: bash scripts/run_yahoo_selective.sh smoke|formal EM_ROOT OUTPUT [cpu|cuda] [extra Python arguments...]' >&2
  exit 2
fi
mode=$1
em_root=$2
output=$3
device=${4:-cuda}
if [[ $# -ge 4 ]]; then shift 4; else shift 3; fi
case "$mode" in
  smoke) opts=(--seeds 2022 --smoke-users 5 --epochs 2 --steps 100 --warmup 20 --batch 16 --hidden 16 --capacity 500 --eval-repeats 2) ;;
  formal) opts=(--seeds 2022 2023 2024 --epochs 10 --steps 10000 --eval-repeats 5) ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
export PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s tests -p test_yahoo_selective.py -v
python -u -m experiments.yahoo_selective.run --em-root "$em_root" --output "$output" \
  --device "$device" --subgroups "${opts[@]}" "$@"
python -m experiments.yahoo_selective.report "$output" --figures
