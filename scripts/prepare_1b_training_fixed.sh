#!/bin/bash
# Prepare and encode the 1B training configuration (macOS compatible)

# Create the Python script
cat > /tmp/run_1b_training.py << 'EOF'
#!/usr/bin/env python3
import os
import sys
import subprocess

print("🚀 1B Token Training with TTRL - Production PoC")
print("==============================================")
print("📊 Configuration:")
print("  - Total tokens: 1 billion")
print("  - 10 stages with progressive difficulty")
print("  - TTRL evaluation at stages 5, 8, 10")
print("  - Target improvement: 2.11x")
print("  - Estimated time: ~6 days")
print("")

# Set environment
os.environ['TRAINING_CONFIG'] = '1B_tokens_with_ttrl'
os.environ['TOTAL_TOKENS'] = '1000000000'
os.environ['ENABLE_TTRL'] = 'true'
os.environ['TTRL_STAGES'] = '5,8,10'

# Change to correct directory
os.chdir('/fast/diffusion_model')

# Run the training with modified parameters
cmd = [
    'python', 'scripts/train_clean_end_to_end_stages_1_10.py',
    '--batches-per-stage', '800',
    '--batch-size', '16',
    '--gradient-accumulation', '16'
]

print("🎯 Starting training with command:")
print(" ".join(cmd))

# Execute
subprocess.run(cmd)
EOF

# Make it executable
chmod +x /tmp/run_1b_training.py

# Base64 encode the script (macOS compatible)
ENCODED_SCRIPT=$(base64 < /tmp/run_1b_training.py | tr -d '\n')

echo "Script encoded successfully"
echo ""

# Create the YAML with the encoded script
cat > /home/user/development/diffusion_model/k8s/rayjob-1b-tokens-base64.yaml << YAML_EOF
apiVersion: ray.io/v1
kind: RayJob
metadata:
  name: rayjob-1b-tokens-base64
  namespace: ray-cluster
spec:
  clusterSelector:
    ray.io/cluster: sedd-ray-cluster
  
  entrypoint: |
    echo "${ENCODED_SCRIPT}" | base64 -d > /tmp/train_1b.py && \
    chmod +x /tmp/train_1b.py && \
    python /tmp/train_1b.py
  
  runtimeEnvYAML: |
    pip:
      - torch==2.1.0
      - transformers==4.35.0
      - mlflow==2.8.0
      - numpy
      - scipy
      - tqdm
      - pyyaml
      - prometheus-client
      - datasets
      - accelerate
      - einops
    env_vars:
      PYTHONPATH: "/fast/diffusion_model:/home/ray"
      MLFLOW_TRACKING_URI: "http://mlflow-server.mlflow.svc.cluster.local:5000"
      MLFLOW_S3_ENDPOINT_URL: "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
      MLFLOW_EXPERIMENT_NAME: "1B-tokens-ttrl-poc"
      MLFLOW_RUN_NAME: "1B_tokens_run"
      AWS_ACCESS_KEY_ID: "any"
      AWS_SECRET_ACCESS_KEY: "any"
      PYTORCH_CUDA_ALLOC_CONF: "max_split_size_mb:512"
      CUDA_VISIBLE_DEVICES: "0"
  
  submissionMode: K8sJobMode
  activeDeadlineSeconds: 604800
  ttlSecondsAfterFinished: 7200
  backoffLimit: 2
YAML_EOF

echo "✅ Created rayjob-1b-tokens-base64.yaml"
echo ""
echo "To deploy:"
echo "  kubectl apply -f k8s/rayjob-1b-tokens-base64.yaml"