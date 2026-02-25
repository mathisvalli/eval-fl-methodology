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

PROJECT_ROOT="$(pwd)"
SCENARIO_DIR="${PROJECT_ROOT}/scenarios/${JOB_NAME}"
PARAM_FILE="${SCENARIO_DIR}/parameters.yaml"

# Templates
TEMPLATE_LAYERS="${PROJECT_ROOT}/scenarios/template_layers_services_simu.yaml"
TEMPLATE_NETWORK="${PROJECT_ROOT}/scenarios/template_network_simu.yaml"
TEMPLATE_WORKFLOW="${PROJECT_ROOT}/scenarios/template_workflow_simu.yaml"

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

get_yaml_value() {
  local key="$1"
  grep -Po "(?<=${key}: ).*" "${PARAM_FILE}" || true
}

escape_sed() {
  printf '%s\n' "$1" | sed -e 's/[\/&]/\\&/g'
}

replace_in_file() {
  local pattern="$1"
  local value="$2"
  local file="$3"
  sed -i "s/${pattern}/$(escape_sed "${value}")/g" "${file}"
}

# ------------------------------------------------------------
# Read parameters
# ------------------------------------------------------------

job_name=$(get_yaml_value "job_name")
strategy=$(get_yaml_value "strategy")
client=$(get_yaml_value "client")
dataset=$(get_yaml_value "dataset")
model=$(get_yaml_value "model")

local_epochs=$(get_yaml_value "local_epochs")
fraction_fit=$(get_yaml_value "fraction_fit")
batch_size=$(get_yaml_value "batch_size")
max_images=$(get_yaml_value "max_images")

temps_reservation=$(get_yaml_value "temps_reservation")
debut_reservation=$(get_yaml_value "debut_reservation")

cluster_A=$(get_yaml_value "cluster_A")
num_clients_A=$(get_yaml_value "num_clients_A")
cluster_B=$(get_yaml_value "cluster_B")
num_clients_B=$(get_yaml_value "num_clients_B")
cluster_C=$(get_yaml_value "cluster_C")
num_clients_C=$(get_yaml_value "num_clients_C")
cluster_D=$(get_yaml_value "cluster_D")
num_clients_D=$(get_yaml_value "num_clients_D")
cluster_E=$(get_yaml_value "cluster_E")
num_clients_E=$(get_yaml_value "num_clients_E")

latency=$(get_yaml_value "latency")
bandwidth=$(get_yaml_value "bandwidth")
loss=$(get_yaml_value "loss")

num_rounds=$(get_yaml_value "num_rounds")

# ------------------------------------------------------------
# Copy templates
# ------------------------------------------------------------

cp "${TEMPLATE_LAYERS}" "${SCENARIO_DIR}/layers_services.yaml"
cp "${TEMPLATE_NETWORK}" "${SCENARIO_DIR}/network.yaml"
cp "${TEMPLATE_WORKFLOW}" "${SCENARIO_DIR}/workflow.yaml"

LAYERS_FILE="${SCENARIO_DIR}/layers_services.yaml"
NETWORK_FILE="${SCENARIO_DIR}/network.yaml"
WORKFLOW_FILE="${SCENARIO_DIR}/workflow.yaml"

# ------------------------------------------------------------
# Modify layers_services.yaml
# ------------------------------------------------------------

replace_in_file "job_name: job_name" "job_name: ${job_name}" "${LAYERS_FILE}"
replace_in_file "walltime: temps_reservation" "walltime: ${temps_reservation}" "${LAYERS_FILE}"
replace_in_file "reservation: debut_reservation" "reservation: ${debut_reservation}" "${LAYERS_FILE}"

replace_in_file "cluster: cluster_A" "cluster: ${cluster_A}" "${LAYERS_FILE}"
replace_in_file "quantity: num_clients_A" "quantity: ${num_clients_A}" "${LAYERS_FILE}"
replace_in_file "cluster: cluster_B" "cluster: ${cluster_B}" "${LAYERS_FILE}"
replace_in_file "quantity: num_clients_B" "quantity: ${num_clients_B}" "${LAYERS_FILE}"
replace_in_file "cluster: cluster_C" "cluster: ${cluster_C}" "${LAYERS_FILE}"
replace_in_file "quantity: num_clients_C" "quantity: ${num_clients_C}" "${LAYERS_FILE}"
replace_in_file "cluster: cluster_D" "cluster: ${cluster_D}" "${LAYERS_FILE}"
replace_in_file "quantity: num_clients_D" "quantity: ${num_clients_D}" "${LAYERS_FILE}"
replace_in_file "cluster: cluster_E" "cluster: ${cluster_E}" "${LAYERS_FILE}"
replace_in_file "quantity: num_clients_E" "quantity: ${num_clients_E}" "${LAYERS_FILE}"

# Remove client blocks with zero quantity
for label in A B C D E; do
  var="num_clients_${label}"
  value="${!var:-0}"
  if [[ "${value}" == "0" ]]; then
    sed -i "/- name: FLClient${label}/,+2d" "${LAYERS_FILE}"
  fi
done

# Remove empty reservation line
clean_debut="${debut_reservation%\"}"
clean_debut="${clean_debut#\"}"
if [[ -z "${clean_debut}" ]]; then
  sed -i '/reservation: ""/d' "${LAYERS_FILE}"
fi

# ------------------------------------------------------------
# Modify network.yaml
# ------------------------------------------------------------

replace_in_file "delay: latency" "delay: ${latency}" "${NETWORK_FILE}"
replace_in_file "rate: bandwidth" "rate: ${bandwidth}" "${NETWORK_FILE}"
replace_in_file "loss: loss" "loss: ${loss}" "${NETWORK_FILE}"

# ------------------------------------------------------------
# Modify workflow.yaml
# ------------------------------------------------------------

replace_in_file "{{strategy}}" "${strategy}" "${WORKFLOW_FILE}"
replace_in_file "{{client}}" "${client}" "${WORKFLOW_FILE}"
replace_in_file "{{dataset}}" "${dataset}" "${WORKFLOW_FILE}"
replace_in_file "{{model}}" "${model}" "${WORKFLOW_FILE}"
replace_in_file "{{local_epochs}}" "${local_epochs}" "${WORKFLOW_FILE}"
replace_in_file "{{fraction_fit}}" "${fraction_fit}" "${WORKFLOW_FILE}"
replace_in_file "{{batch_size}}" "${batch_size}" "${WORKFLOW_FILE}"
replace_in_file "{{max_images}}" "${max_images}" "${WORKFLOW_FILE}"
replace_in_file "{{num_rounds}}" "${num_rounds}" "${WORKFLOW_FILE}"

echo "E2Clab simulation files generated successfully."