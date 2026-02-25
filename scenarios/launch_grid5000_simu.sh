#!/usr/bin/env bash

set -euo pipefail

# ------------------------------------------------------------
# Usage
# ------------------------------------------------------------
if [ $# -lt 1 ]; then
  echo "Usage: $0 <job_name>"
  exit 1
fi

JOB_NAME="$1"

# ------------------------------------------------------------
# Configuration (edit if needed)
# ------------------------------------------------------------

# Local project root
LOCAL_PROJECT_DIR="$(pwd)"

# Optional rsync exclude file (set to empty if unused)
EXCLUDE_FILE="./exclude.txt"

# Grid5000 access
REMOTE_USER="${USER}"
ACCESS_HOST="access.grid5000.fr"
CLUSTER_NODE="lille"
REMOTE_BASE_DIR="/home/${REMOTE_USER}/${CLUSTER_NODE}/fl-update"

# Scenario directory
SCENARIO_DIR="fl-update/scenarios/${JOB_NAME}"

# ------------------------------------------------------------
# Generate scenario files
# ------------------------------------------------------------

bash "${LOCAL_PROJECT_DIR}/scenarios/generate_parameters_file.sh"
bash "${LOCAL_PROJECT_DIR}/scenarios/generate_e2clab_files_simu.sh" "${JOB_NAME}"

# ------------------------------------------------------------
# Sync project to cluster
# ------------------------------------------------------------

echo "Syncing project to ${CLUSTER_NODE}..."

rsync -chavzP --delete \
  --exclude-from="${EXCLUDE_FILE}" \
  "${LOCAL_PROJECT_DIR}/" \
  "${REMOTE_USER}@${ACCESS_HOST}:${REMOTE_BASE_DIR}"

# ------------------------------------------------------------
# Remote execution via tmux
# ------------------------------------------------------------

echo "Launching workflow on ${CLUSTER_NODE}..."

ssh -tt "${CLUSTER_NODE}.grid5000.fr" <<EOF
set -e

tmux new-session -d -s e2clab_session

tmux send-keys -t e2clab_session "source e2clab_env/bin/activate" C-m
tmux send-keys -t e2clab_session "e2clab layers-services ${SCENARIO_DIR}/ fl-update/" C-m
tmux send-keys -t e2clab_session "e2clab network ${SCENARIO_DIR}/" C-m
tmux send-keys -t e2clab_session "e2clab workflow ${SCENARIO_DIR}/ launch" C-m
tmux send-keys -t e2clab_session "e2clab finalize ${SCENARIO_DIR}/" C-m
tmux send-keys -t e2clab_session "e2clab destroy ${SCENARIO_DIR}/" C-m

exit
EOF

echo "Deployment script completed."