#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/metrics/aligned}"
SUMMARY="${SUMMARY:-$REPO_ROOT/reproduce/outputs/metrics/summary_metrics_aggregate.csv}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/reproduce/outputs/figures}"

echo "Generating paper figures from aligned metrics and aggregate summaries."
echo "Aligned metrics directory: $DATA_DIR"
echo "Summary CSV: $SUMMARY"
echo "Output directory: $OUT_DIR"

if [[ ! -d "$DATA_DIR" ]]; then
  echo "ERROR: missing aligned metrics directory: $DATA_DIR" >&2
  echo "Place the external data folder contents under data/ as described in DATA.md." >&2
  exit 1
fi

if ! compgen -G "$DATA_DIR/metrics_*.csv" > /dev/null; then
  echo "ERROR: no metrics_*.csv files found in: $DATA_DIR" >&2
  exit 1
fi

if [[ ! -f "$SUMMARY" ]]; then
  echo "ERROR: missing summary CSV: $SUMMARY" >&2
  echo "Run reproduce/04_compute_metrics.sh first." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

python3 "$REPO_ROOT/analysis/scripts/generate_trajectory_figures.py" \
  --dir "$DATA_DIR" \
  --out "$OUT_DIR"

python3 "$REPO_ROOT/analysis/scripts/generate_summary_figures.py" \
  --summary "$SUMMARY" \
  --out "$OUT_DIR"

echo "Figures written to: $OUT_DIR"
