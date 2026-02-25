#!/usr/bin/env bash

set -euo pipefail

# Resolve artifact root (directory where this script is located)
ARTIFACT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SCRIPT_DIR="$ARTIFACT_ROOT/plot/scripts"
EXPERIMENTS_DIR="$ARTIFACT_ROOT/plot/experiments"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "=== Running Artifact Processing Pipeline ==="
echo "Artifact root: $ARTIFACT_ROOT"
echo "Python: $PYTHON_BIN"
echo

scripts=(
    generate_run_log.py
    parse_run_log.py
    parse_datapoint_client_selection.py
    parse_metrics.py
    repair_metrics_txt.py
    parse_lille_csv.py
    parse_trackers.py
    parse_kwollect_data.py
    parse_psutil_network_data.py
)

shopt -s nullglob

for run_dir in "$EXPERIMENTS_DIR"/run*; do
    [ -d "$run_dir" ] || continue

    RUN_NAME="$(basename "$run_dir")"
    echo "Processing run: $RUN_NAME"

    for script in "${scripts[@]}"; do
        SCRIPT_PATH="$SCRIPT_DIR/$script"

        if [ ! -f "$SCRIPT_PATH" ]; then
            echo "ERROR: Missing script: $SCRIPT_PATH"
            exit 1
        fi

        echo "  -> $script"
        "$PYTHON_BIN" "$SCRIPT_PATH" "$RUN_NAME"
    done

    echo
done

echo "Running summary scripts..."

"$PYTHON_BIN" "$SCRIPT_DIR/generate_run_table.py"
"$PYTHON_BIN" "$SCRIPT_DIR/generate_run_csv_com.py"
"$PYTHON_BIN" "$SCRIPT_DIR/plot_table_runs.py"

echo
echo "Pipeline completed successfully."