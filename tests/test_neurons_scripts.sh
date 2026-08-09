#!/bin/bash
# Smoke test for neuron scripts (make_config.py, train_models.py, ingest_models.py)
# Tests that each script runs without errors using minimal parameters.
#
# Note: estimate_pws.py is not tested here because it requires pws_cutoff in the
# training config and a best.ckpt symlink at spec.output_dir/best.ckpt that the
# training script does not currently create.

set -e

echo "=== Neuron Scripts Smoke Test ==="
echo

PROJECT_ROOT="$(pwd)"
TEST_DIR="$PROJECT_ROOT/tests/smoke_test_output"
DATASET="$PROJECT_ROOT/data/barmovie0113extended.data"

rm -rf "$TEST_DIR"
mkdir -p "$TEST_DIR"

if [ ! -f "$DATASET" ]; then
    echo "ERROR: Dataset not found at $DATASET"
    echo "Skipping smoke test (requires real neuron data)"
    exit 1
fi

# 1. make_config.py — verify it accepts an output path and writes valid JSON
echo "--- 1. make_config.py ---"
python scripts/neurons/make_config.py "$TEST_DIR/config.json" \
    || { echo "FAILED: make_config.py crashed"; exit 1; }
[ -f "$TEST_DIR/config.json" ] || { echo "FAILED: config.json not created"; exit 1; }
python -c "import json; json.load(open('$TEST_DIR/config.json'))" \
    || { echo "FAILED: config.json is not valid JSON"; exit 1; }
echo "✓ Config generated"
echo

# 2. train_models.py — minimal config (1 neuron, small model, 1 version)
echo "--- 2. train_models.py ---"
cat > "$TEST_DIR/train_config.json" <<EOF
{
  "dataset_path": "$DATASET",
  "pws_cutoff": 50000000,
  "models": [
    {
      "neurons": [0],
      "name": "neuron_0",
      "output_dir": "$TEST_DIR/neuron_0",
      "hidden_size": 8,
      "num_layers": 2,
      "kernel_size": 4,
      "max_epochs": 5,
      "version": 0
    }
  ]
}
EOF

python scripts/neurons/train_models.py "$TEST_DIR/train_config.json" \
    || { echo "FAILED: train_models.py crashed"; exit 1; }

CKPT=$(find "$TEST_DIR/neuron_0" -name "*.ckpt" 2>/dev/null | head -1)
[ -n "$CKPT" ] || { echo "FAILED: No checkpoint created under $TEST_DIR/neuron_0"; exit 1; }
echo "✓ Training completed: $CKPT"
echo

# 3. ingest_models.py — verify all four tables are populated
echo "--- 3. ingest_models.py ---"
python scripts/neurons/ingest_models.py \
    --scan-dir "$TEST_DIR" \
    --db "$TEST_DIR/models.duckdb" \
    || { echo "FAILED: ingest_models.py crashed"; exit 1; }

[ -f "$TEST_DIR/models.duckdb" ] || { echo "FAILED: models.duckdb not created"; exit 1; }

python -c "
import duckdb
con = duckdb.connect('$TEST_DIR/models.duckdb')
for table in ['models', 'metrics', 'rates', 'correlations']:
    n = con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
    assert n > 0, f'Table {table} is empty'
    print(f'  {table}: {n} rows')
" || { echo "FAILED: DuckDB validation failed"; exit 1; }
echo "✓ Ingest completed"

echo
echo "=== ALL TESTS PASSED ==="
