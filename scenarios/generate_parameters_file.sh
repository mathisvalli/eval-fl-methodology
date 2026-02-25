#!/usr/bin/env bash

set -euo pipefail

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

PROJECT_ROOT="$(pwd)"
CSV_FILE="${PROJECT_ROOT}/artifacts/conf/experiments.csv"
YAML_TEMPLATE="${PROJECT_ROOT}/scenarios/template_parameters.yaml"
SCENARIOS_DIR="${PROJECT_ROOT}/scenarios"

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

escape_for_sed() {
  printf '%s\n' "$1" | sed -e 's/[\/&]/\\&/g'
}

replace_placeholder() {
  local key="$1"
  local value="$2"
  local file="$3"

  sed -i "s/\${ ${key} }/$(escape_for_sed "${value}")/g" "${file}"
}

# ------------------------------------------------------------
# Main Loop
# ------------------------------------------------------------

tail -n +2 "${CSV_FILE}" | while IFS=, read -r \
  job_name strategy client dataset model local_epochs fraction_fit batch_size max_images \
  temps_reservation debut_reservation \
  cluster_A num_clients_A \
  cluster_B num_clients_B \
  cluster_C num_clients_C \
  cluster_D num_clients_D \
  cluster_E num_clients_E \
  latency bandwidth loss num_rounds num_nodes completed

do
  [ -z "${job_name}" ] && continue

  echo "Generating YAML for ${job_name}..."

  JOB_DIR="${SCENARIOS_DIR}/${job_name}"
  mkdir -p "${JOB_DIR}"

  YAML_OUTPUT="${JOB_DIR}/parameters.yaml"
  cp "${YAML_TEMPLATE}" "${YAML_OUTPUT}"

  # Replace placeholders
  replace_placeholder "job_name" "${job_name}" "${YAML_OUTPUT}"
  replace_placeholder "strategy" "${strategy}" "${YAML_OUTPUT}"
  replace_placeholder "client" "${client}" "${YAML_OUTPUT}"
  replace_placeholder "dataset" "${dataset}" "${YAML_OUTPUT}"
  replace_placeholder "model" "${model}" "${YAML_OUTPUT}"
  replace_placeholder "local_epochs" "${local_epochs}" "${YAML_OUTPUT}"
  replace_placeholder "fraction_fit" "${fraction_fit}" "${YAML_OUTPUT}"
  replace_placeholder "batch_size" "${batch_size}" "${YAML_OUTPUT}"
  replace_placeholder "max_images" "${max_images}" "${YAML_OUTPUT}"

  replace_placeholder "temps_reservation" "${temps_reservation}" "${YAML_OUTPUT}"
  replace_placeholder "debut_reservation" "${debut_reservation}" "${YAML_OUTPUT}"

  replace_placeholder "cluster_A" "${cluster_A}" "${YAML_OUTPUT}"
  replace_placeholder "num_clients_A" "${num_clients_A}" "${YAML_OUTPUT}"
  replace_placeholder "cluster_B" "${cluster_B}" "${YAML_OUTPUT}"
  replace_placeholder "num_clients_B" "${num_clients_B}" "${YAML_OUTPUT}"
  replace_placeholder "cluster_C" "${cluster_C}" "${YAML_OUTPUT}"
  replace_placeholder "num_clients_C" "${num_clients_C}" "${YAML_OUTPUT}"
  replace_placeholder "cluster_D" "${cluster_D}" "${YAML_OUTPUT}"
  replace_placeholder "num_clients_D" "${num_clients_D}" "${YAML_OUTPUT}"
  replace_placeholder "cluster_E" "${cluster_E}" "${YAML_OUTPUT}"
  replace_placeholder "num_clients_E" "${num_clients_E}" "${YAML_OUTPUT}"

  replace_placeholder "latency" "${latency}" "${YAML_OUTPUT}"
  replace_placeholder "bandwidth" "${bandwidth}" "${YAML_OUTPUT}"
  replace_placeholder "loss" "${loss}" "${YAML_OUTPUT}"
  replace_placeholder "num_rounds" "${num_rounds}" "${YAML_OUTPUT}"

  # Remove lines containing "None"
  sed -i '/None/d' "${YAML_OUTPUT}"

done

echo "YAML files generated successfully."