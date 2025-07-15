#!/bin/bash
# Automatic monitoring and recovery for SEDD training on Ray cluster
# Runs every 30 minutes to check job status and restart if needed

set -e

# Load environment variables from .env file if it exists
if [ -f .env ]; then
    set -a  # Automatically export variables
    source <(cat .env | grep -v '^#' | grep -v '^$')
    set +a  # Stop automatically exporting
fi

# Configuration from environment variables with fallbacks
RAY_ADDRESS="${RAY_DASHBOARD_URL:-${RAY_ADDRESS:-http://<gpu-host>:31265}}"
MLFLOW_URI="${MLFLOW_TRACKING_URI:-http://<gpu-host>:30500}"
CONFIG_FILE="configs/sedd_7hr_training.yaml"
MAX_RUNTIME_HOURS=8
LOG_FILE="auto_monitor.log"
STATUS_FILE="TRAINING_STATUS.md"

# Export Ray address
export RAY_ADDRESS

echo "[$(date)] Starting automatic monitoring for SEDD training" | tee -a "$LOG_FILE"

# Track start time
START_TIME=$(date +%s)
MAX_RUNTIME_SECONDS=$((MAX_RUNTIME_HOURS * 3600))

# Function to update status file
update_status() {
    local status="$1"
    local details="$2"
    cat > "$STATUS_FILE" << EOF
# SEDD Training Status

**Last Updated**: $(date)
**Status**: $status
**Details**: $details

## Active Jobs
\`\`\`
$(ray job list 2>/dev/null | grep -E "raysubmit_|PENDING|RUNNING" || echo "No active jobs")
\`\`\`

## Ray Cluster Resources
\`\`\`
$(curl -s "${RAY_ADDRESS}/api/cluster/resources" 2>/dev/null | jq '.' || echo "Could not fetch resources")
\`\`\`
EOF
}

# Function to find the latest job
find_latest_job() {
    ray job list 2>/dev/null | grep -E "raysubmit_" | head -1 | grep -o "raysubmit_[a-zA-Z0-9]*" || echo ""
}

# Function to check if job is healthy
is_job_healthy() {
    local job_id="$1"
    local status=$(ray job status "$job_id" 2>/dev/null | grep -E "Status for job" || echo "")

    if echo "$status" | grep -E "RUNNING|PENDING" > /dev/null; then
        return 0
    else
        return 1
    fi
}

# Function to submit new training job
submit_training() {
    echo "[$(date)] Submitting new training job..." | tee -a "$LOG_FILE"

    ray job submit \
        --address "$RAY_ADDRESS" \
        --working-dir . \
        --runtime-env-json='{"pip": ["torch>=2.0.0", "transformers>=4.30.0", "numpy>=1.21.0", "scipy>=1.10.0", "pyyaml>=6.0", "mlflow>=2.0.0", "tensorboard>=2.16.0", "tqdm>=4.65.0", "datasets>=2.12.0"], "env_vars": {"TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1", "PYTHONPATH": ".:./src"}, "excludes": ["__pycache__", "*.pyc", ".git", ".pytest_cache", "logs/", "checkpoints/", "*.egg-info", ".venv/", "docs/", "tests/", "*.md", "temp_diffucoder/"]}' \
        -- python train.py --mode=ray --config="$CONFIG_FILE" \
        2>&1 | tee -a "$LOG_FILE"
}

# Main monitoring loop
while true; do
    # Check runtime limit
    CURRENT_TIME=$(date +%s)
    ELAPSED_TIME=$((CURRENT_TIME - START_TIME))

    if [ $ELAPSED_TIME -gt $MAX_RUNTIME_SECONDS ]; then
        echo "[$(date)] Maximum runtime of $MAX_RUNTIME_HOURS hours exceeded. Stopping monitoring." | tee -a "$LOG_FILE"
        update_status "STOPPED" "Maximum runtime exceeded"
        break
    fi

    # Find current job
    CURRENT_JOB=$(find_latest_job)

    if [ -z "$CURRENT_JOB" ]; then
        echo "[$(date)] No active job found. Submitting new training job..." | tee -a "$LOG_FILE"
        update_status "RESTARTING" "No active job found, submitting new one"
        submit_training
    else
        echo "[$(date)] Checking job: $CURRENT_JOB" | tee -a "$LOG_FILE"

        if is_job_healthy "$CURRENT_JOB"; then
            echo "[$(date)] Job $CURRENT_JOB is healthy" | tee -a "$LOG_FILE"

            # Get training metrics if available
            LOGS=$(ray job logs "$CURRENT_JOB" 2>/dev/null | tail -20 || echo "No logs")
            update_status "RUNNING" "Job $CURRENT_JOB is healthy"

            # Check for specific errors in logs
            if echo "$LOGS" | grep -E "CUDA out of memory|RuntimeError|ModuleNotFoundError" > /dev/null; then
                echo "[$(date)] Error detected in logs. Stopping job and restarting..." | tee -a "$LOG_FILE"
                ray job stop "$CURRENT_JOB" 2>/dev/null || true
                sleep 10
                submit_training
            fi
        else
            echo "[$(date)] Job $CURRENT_JOB is not healthy. Checking details..." | tee -a "$LOG_FILE"

            # Get job status
            STATUS=$(ray job status "$CURRENT_JOB" 2>/dev/null || echo "")

            if echo "$STATUS" | grep "FAILED" > /dev/null; then
                echo "[$(date)] Job failed. Error details:" | tee -a "$LOG_FILE"
                echo "$STATUS" | tee -a "$LOG_FILE"

                # Analyze failure and potentially fix
                if echo "$STATUS" | grep "ModuleNotFoundError" > /dev/null; then
                    echo "[$(date)] Module import error detected. Retrying with fixed imports..." | tee -a "$LOG_FILE"
                    update_status "FIXING" "Module import error, retrying"
                elif echo "$STATUS" | grep "CUDA" > /dev/null; then
                    echo "[$(date)] CUDA error detected. Waiting for GPU resources..." | tee -a "$LOG_FILE"
                    update_status "WAITING" "CUDA error, waiting for GPU"
                    sleep 300  # Wait 5 minutes for GPU
                fi

                # Submit new job
                submit_training
            elif echo "$STATUS" | grep "SUCCEEDED" > /dev/null; then
                echo "[$(date)] Training completed successfully!" | tee -a "$LOG_FILE"
                update_status "COMPLETED" "Training finished successfully"
                break
            fi
        fi
    fi

    # Check MLflow for training progress
    echo "[$(date)] Checking MLflow metrics..." | tee -a "$LOG_FILE"
    MLFLOW_RESPONSE=$(curl -s "${MLFLOW_URI}/api/2.0/mlflow/experiments/list" 2>/dev/null)
    if echo "$MLFLOW_RESPONSE" | jq . >/dev/null 2>&1; then
        echo "$MLFLOW_RESPONSE" | jq '.experiments[] | select(.name == "sedd_enhanced_7hr")' >> "$LOG_FILE" 2>/dev/null || echo "No matching MLflow experiment found" >> "$LOG_FILE"
    else
        echo "MLflow API unavailable or returned non-JSON response" >> "$LOG_FILE"
    fi

    # Wait before next check
    echo "[$(date)] Waiting 30 minutes before next check..." | tee -a "$LOG_FILE"
    sleep 1800  # 30 minutes
done

echo "[$(date)] Monitoring script completed" | tee -a "$LOG_FILE"
