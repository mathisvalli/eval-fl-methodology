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
# Configuration
# ------------------------------------------------------------

LOCAL_PROJECT_DIR="$(pwd)"
EXCLUDE_FILE="./exclude.txt"

REMOTE_USER="${USER}"
ACCESS_HOST="access.grid5000.fr"

# List of clusters to sync to
CLUSTERS=("lille" "rennes" "nantes" "nancy")

SCENARIO_DIR="fl-update/scenarios/${JOB_NAME}"

# ------------------------------------------------------------
# Generate scenario files
# ------------------------------------------------------------

bash "${LOCAL_PROJECT_DIR}/scenarios/generate_parameters_file.sh"
bash "${LOCAL_PROJECT_DIR}/scenarios/generate_e2clab_files.sh" "${JOB_NAME}"

# ------------------------------------------------------------
# Sync project to clusters
# ------------------------------------------------------------

sync_to_node() {
  local node="$1"
  local remote_path="/home/${REMOTE_USER}/${node}/fl-update"

  echo "Syncing to ${node}..."

  rsync -chavzP --delete \
    --exclude-from="${EXCLUDE_FILE}" \
    "${LOCAL_PROJECT_DIR}/" \
    "${REMOTE_USER}@${ACCESS_HOST}:${remote_path}"
}

for cluster in "${CLUSTERS[@]}"; do
  sync_to_node "${cluster}"
done

# ------------------------------------------------------------
# Launch workflow (primary cluster)
# ------------------------------------------------------------

PRIMARY_CLUSTER="lille"

echo "Launching workflow on ${PRIMARY_CLUSTER}..."

ssh -tt "${PRIMARY_CLUSTER}.grid5000.fr" <<EOF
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

echo "Deployment completed."