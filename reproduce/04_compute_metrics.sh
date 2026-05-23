#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/metrics/aligned}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/reproduce/outputs/metrics}"

echo "Computing paper metric summaries from aligned per-run CSVs."
echo "Input directory: $DATA_DIR"
echo "Output directory: $OUT_DIR"

if [[ ! -d "$DATA_DIR" ]]; then
  echo "ERROR: missing aligned metrics directory: $DATA_DIR" >&2
  echo "See DATA.md for the external data archive layout." >&2
  exit 1
fi
if ! compgen -G "$DATA_DIR/metrics_ekf_*.csv" > /dev/null; then
  echo "ERROR: no metrics_ekf_*.csv files found in $DATA_DIR" >&2
  exit 1
fi
if ! compgen -G "$DATA_DIR/metrics_koopman_*.csv" > /dev/null; then
  echo "ERROR: no metrics_koopman_*.csv files found in $DATA_DIR" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

python3 "$REPO_ROOT/analysis/scripts/summarize_metrics.py" \
  --dir "$DATA_DIR" \
  --out "$OUT_DIR"

echo "Metric summaries written to: $OUT_DIR"
