#!/usr/bin/env bash

set -euo pipefail

# ------------------------------------------------------------
# Usage
# ------------------------------------------------------------
if [ $# -lt 1 ]; then
  echo "Usage: $0 <run_name>"
  exit 1
fi

RUN_NAME="$1"

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

LOCAL_PROJECT_DIR="$(pwd)"
REMOTE_USER="${USER}"
ACCESS_HOST="access.grid5000.fr"

# Clusters to collect from
CLUSTERS=("rennes" "nantes" "lille" "nancy")

REMOTE_BASE_DIR="/home/${REMOTE_USER}"

LOCAL_OUTPUTS_DIR="${LOCAL_PROJECT_DIR}/grid5000-outputs"
LOCAL_SCENARIOS_DIR="${LOCAL_PROJECT_DIR}/grid5000-scenarios"

DEST_BASE_DIR="${LOCAL_PROJECT_DIR}/artifacts/plot/experiments"
RUN_DIR="${DEST_BASE_DIR}/${RUN_NAME}"
DATA_DIR="${RUN_DIR}/data"
PLOTS_DIR="${RUN_DIR}/plots"

# ------------------------------------------------------------
# Sync from clusters
# ------------------------------------------------------------

sync_outputs_from_node() {
  local node="$1"
  echo "Syncing outputs from ${node}..."
  rsync -chavzP \
    "${REMOTE_USER}@${ACCESS_HOST}:${REMOTE_BASE_DIR}/${node}/fl-update/outputs/" \
    "${LOCAL_OUTPUTS_DIR}/"
}

sync_scenarios_from_node() {
  local node="$1"
  echo "Syncing scenarios from ${node}..."
  rsync -chavzP \
    "${REMOTE_USER}@${ACCESS_HOST}:${REMOTE_BASE_DIR}/${node}/fl-update/scenarios/${RUN_NAME}/" \
    "${LOCAL_SCENARIOS_DIR}/${RUN_NAME}/"
}

for cluster in "${CLUSTERS[@]}"; do
  sync_outputs_from_node "${cluster}"
done

# Only scenario from primary cluster (adjust if needed)
sync_scenarios_from_node "lille"

# ------------------------------------------------------------
# Prepare destination directories
# ------------------------------------------------------------

mkdir -p "${DATA_DIR}"
mkdir -p "${PLOTS_DIR}"

# ------------------------------------------------------------
# Copy relevant files
# ------------------------------------------------------------

SOURCE_DIRS=(
  "${LOCAL_SCENARIOS_DIR}/${RUN_NAME}/"
  "${LOCAL_OUTPUTS_DIR}/"
)

for dir in "${SOURCE_DIRS[@]}"; do
  if [ -d "${dir}" ]; then
    find "${dir}" -type f \
      \( -name "*.txt" -o -name "*.log" -o -name "*.csv" -o -name "*.prof" \) \
      -exec cp {} "${DATA_DIR}/" \;
  fi
done

echo "Files copied to ${DATA_DIR}"

# ------------------------------------------------------------
# Cleanup temporary directories
# ------------------------------------------------------------

rm -rf "${LOCAL_OUTPUTS_DIR}"
mkdir -p "${LOCAL_OUTPUTS_DIR}"

echo "Collection completed successfully."