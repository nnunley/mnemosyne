#!/bin/bash

# This script provides a consistent way to launch training jobs on the Kubernetes cluster.
# It automatically applies the correct Kustomize overlay and substitutes the training
# configuration into the job manifest.

set -e

# --- Configuration ---

# The Kustomize overlay to use for the deployment.
KUSTOMIZE_OVERLAY="production"

# The path to the training job manifest in the Kustomize base.
TRAINING_JOB_BASE="k8s/kustomize/base/training-job"

# --- Functions ---

function usage() {
    cat <<EOF
Usage: $0 -c <config_file> [-n <job_name>]

Options:
  -c <config_file>   Path to the training configuration file (e.g., configs/foundation_training.yaml).
  -n <job_name>      (Optional) A name for the training job. If not provided, one will be generated from the config file name.
  -h                 Display this help message.
EOF
    exit 1
}

# --- Main Script ---

# Parse command-line arguments
while getopts "c:n:h" opt; do
    case ${opt} in
        c )
            CONFIG_FILE=$OPTARG
            ;;
        n )
            JOB_NAME=$OPTARG
            ;;
        h )
            usage
            ;;
        \? )
            usage
            ;;
    esac
done

# Validate that a config file was provided
if [ -z "${CONFIG_FILE}" ]; then
    echo "Error: A configuration file must be provided with the -c option."
    usage
fi

# If a job name was not provided, generate one from the config file name
if [ -z "${JOB_NAME}" ]; then
    JOB_NAME=$(basename "${CONFIG_FILE}" .yaml | tr '_' '-')-$(date +%s)
fi

# Create a temporary directory for the Kustomize build
BUILD_DIR=$(mktemp -d)

# Copy the training job base to the build directory
cp -r "${TRAINING_JOB_BASE}"/* "${BUILD_DIR}"

# Substitute the config file path and job name into the training job manifest
# Note: This uses sed with different delimiters to avoid issues with file paths
# containing slashes.
sed -i "" "s|ARGS_PLACEHOLDER|${CONFIG_FILE}|" "${BUILD_DIR}/training-job.yaml"
sed -i "" "s/name: sedd-training-job/name: ${JOB_NAME}/" "${BUILD_DIR}/training-job.yaml"



# Apply the Kustomize overlay and the modified training job
# We use kustomize build to generate the final manifest, then pipe it to kubectl apply
kubectl kustomize "k8s/kustomize/overlays/${KUSTOMIZE_OVERLAY}" | kubectl apply -f -
kubectl kustomize "${BUILD_DIR}" | kubectl apply -f -

# Clean up the temporary directory
rm -rf "${BUILD_DIR}"

echo "Successfully submitted training job '${JOB_NAME}' to the cluster."
