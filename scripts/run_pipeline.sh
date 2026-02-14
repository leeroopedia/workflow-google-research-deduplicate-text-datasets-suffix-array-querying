#!/usr/bin/env bash
# End-to-end pipeline: load dataset, build suffix array, query.
#
# Usage:
#   bash scripts/run_pipeline.sh
#
# Prerequisites:
#   - pip install -r requirements.txt
#   - cd rust_cli && cargo build --release && cd ..

set -euo pipefail

DATASET_NAME="${DATASET_NAME:-wikitext}"
DATASET_SUBSET="${DATASET_SUBSET:-wikitext-103-raw-v1}"
DATASET_SPLIT="${DATASET_SPLIT:-test}"
SAVE_DIR="${SAVE_DIR:-data}"
QUERY="${QUERY:-the}"
RUST_BINARY="${RUST_BINARY:-rust_cli/target/release/dedup_dataset}"

echo "=== Step 1: Load and Serialize Dataset ==="
python scripts/load_dataset.py \
    --source huggingface \
    --name "$DATASET_NAME" \
    --subset "$DATASET_SUBSET" \
    --split "$DATASET_SPLIT" \
    --save_dir "$SAVE_DIR"

DATA_PATH="${SAVE_DIR}/${DATASET_NAME}.${DATASET_SPLIT}"

echo ""
echo "=== Step 2: Build Suffix Array ==="
python scripts/build_suffix_array.py \
    --data_path "$DATA_PATH" \
    --rust_binary "$RUST_BINARY"

echo ""
echo "=== Step 3: Query for Substring Occurrences ==="
python scripts/query.py \
    --data_path "$DATA_PATH" \
    --query "$QUERY" \
    --rust_binary "$RUST_BINARY"

echo ""
echo "=== Pipeline Complete ==="
