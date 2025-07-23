#!/bin/bash
# Submit independent training jobs to Ray cluster
# Each job gets 1 GPU and runs completely independently

RAY_ADDRESS="${RAY_ADDRESS:-ray://sedd-ray-cluster-head-svc:10001}"
SCRIPT_DIR="/home/user/development/diffusion_model/scripts"

echo "🚀 Submitting Independent GPU Jobs to Ray"
echo "========================================"
echo "Ray Address: $RAY_ADDRESS"
echo "Available GPUs: 2"
echo ""

# Function to submit a job
submit_job() {
    local stage=$1
    local threshold=$2
    local tag=$3
    
    echo "📤 Submitting: Stage $stage, Threshold $threshold% ($tag)"
    
    ray job submit \
        --address "$RAY_ADDRESS" \
        --num-gpus 1 \
        --runtime-env-json "{
            \"pip\": [\"torch\", \"numpy\", \"mlflow\", \"psutil\"],
            \"env_vars\": {
                \"MLFLOW_TRACKING_URI\": \"http://<gpu-host>:30500\",
                \"MLFLOW_EXPERIMENT_NAME\": \"stage-${stage}-threshold-${threshold}\",
                \"CUDA_VISIBLE_DEVICES\": \"0\"
            }
        }" \
        --job-id "stage-${stage}-threshold-${threshold}-${tag}" \
        -- python "$SCRIPT_DIR/train_clean_end_to_end_stages_1_10.py" \
            --start-stage $stage \
            --end-stage $stage \
            --perplexity-threshold $threshold \
            --num-gpus 1 \
            --tag "$tag"
}

# Submit jobs - Ray will run 2 at a time (you have 2 GPUs)
submit_job 1 10 "sensitive"
submit_job 1 15 "standard"
submit_job 1 20 "conservative"

submit_job 4 15 "mercury"
submit_job 7 12 "perplexity"
submit_job 10 18 "safety"

echo ""
echo "✅ All jobs submitted!"
echo "📊 Monitor at: http://<gpu-host>:8265 (Ray Dashboard)"
echo "📈 Results at: http://<gpu-host>:30500 (MLflow)"
echo ""
echo "🔍 Ray will automatically schedule jobs across available GPUs"
echo "   - Running: 2 jobs (1 per GPU)"
echo "   - Queued: Remaining jobs"