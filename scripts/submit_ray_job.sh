#!/bin/bash
# Submit SEDD training job to Ray cluster

CONFIG=${1:-configs/sedd_stage1_test.yaml}
RAY_ADDRESS=${RAY_ADDRESS:-http://<gpu-host>:31011}

echo "🚀 Submitting SEDD training job to Ray cluster"
echo "📊 Config: $CONFIG"
echo "🔗 Ray Dashboard: $RAY_ADDRESS"

# Create a job submission script
cat > /tmp/sedd_ray_job.py << 'EOF'
import os
import sys

# Set environment variables
os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow-server.mlflow.svc.cluster.local:5000"
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
os.environ["AWS_ACCESS_KEY_ID"] = "any"
os.environ["AWS_SECRET_ACCESS_KEY"] = "any"

# Import the training script
sys.path.append("/home/ray/workspace")
from train import main

# Run training
sys.argv = ["train.py", "--mode=ray", "--config=$CONFIG"]
main()
EOF

# Submit the job
ray job submit \
    --address "$RAY_ADDRESS" \
    --working-dir . \
    --runtime-env-json '{"pip": ["torch>=2.0.0", "transformers>=4.30.0", "datasets>=2.14.0", "mlflow>=2.9.0", "einops", "scipy", "omegaconf", "pydantic"], "env_vars": {"PYTHONUNBUFFERED": "1"}}' \
    -- python /tmp/sedd_ray_job.py
