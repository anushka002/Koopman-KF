#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/training/koopman_input_basis}"
OUTPUT="${OUTPUT:-$REPO_ROOT/data/models/koopman_model.npz}"

echo "Training Koopman model from input-basis MOCAP CSVs."
echo "Input directory: $DATA_DIR"
echo "Output model: $OUTPUT"

if [[ ! -d "$DATA_DIR" ]]; then
  echo "ERROR: missing training data directory: $DATA_DIR" >&2
  echo "See DATA.md for the external data archive layout." >&2
  exit 1
fi

for basis in 0 1 2; do
  if ! compgen -G "$DATA_DIR/mocap_koopman_basis${basis}_*.csv" > /dev/null; then
    echo "ERROR: missing mocap_koopman_basis${basis}_*.csv files in $DATA_DIR" >&2
    exit 1
  fi
done

mkdir -p "$(dirname "$OUTPUT")"

python3 "$REPO_ROOT/analysis/scripts/train_koopman_model.py" \
  --basis0_dir "$DATA_DIR" \
  --basis1_dir "$DATA_DIR" \
  --basis2_dir "$DATA_DIR" \
  --v1 0.2 \
  --omega2 0.5 \
  --target_dt 0.032 \
  --output "$OUTPUT"

echo "Koopman model written to: $OUTPUT"
