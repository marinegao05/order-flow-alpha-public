#!/usr/bin/env bash
# Run one symbol and a D+7 placebo, or the complete two-symbol comparison.
# bash scripts/run_all.sh [BTCUSDT|ETHUSDT|all]
# Raw downloads and the daily grids need substantial space.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
workers="${WORKERS:-2}"
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
out=reports/full
case "${1:-BTCUSDT}" in
  all) symbols=(BTCUSDT ETHUSDT); lags=(3 7 11) ;;
  BTCUSDT|ETHUSDT) symbols=("${1:-BTCUSDT}"); lags=(7) ;;
  *) echo "Expected BTCUSDT, ETHUSDT or all" >&2; exit 2 ;;
esac

"$PY" -m pytest tests/ -q
"$PY" scripts/01_build_grid.py --workers "$workers"
for symbol in "${symbols[@]}"; do
  "$PY" scripts/02_factor_eval.py --symbol "$symbol" --out "$out" --workers "$workers"
  for lag in "${lags[@]}"; do
    folder="reports/placebo_lag$lag"
    if [ "$lag" = 7 ]; then folder=reports/placebo; fi
    "$PY" scripts/02_factor_eval.py --symbol "$symbol" --placebo-lag "$lag" --out "$folder" --workers "$workers"
  done
  "$PY" scripts/03_multiple_testing.py --symbol "$symbol" --in "$out"
  for stage in 04_backtest 05_factor_structure 07_maker 08_robustness; do
    "$PY" "scripts/$stage.py" --symbol "$symbol" --in "$out" --workers "$workers"
  done
  "$PY" scripts/check_results.py --symbol "$symbol" --in "$out"
done

# The main figures are anchored to BTC. Run after the comparison is complete.
"$PY" scripts/06_figures.py --symbol "${symbols[0]}" --in "$out"
