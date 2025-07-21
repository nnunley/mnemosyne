#!/bin/bash
set -e

echo "🚀 Deploying SEDD code to Ray cluster..."

# Create a pod with the code mounted
cat <<EOF | kubectl apply -f -
apiVersion: v1
kind: Pod
metadata:
  name: sedd-code-deployer
  namespace: ray-cluster
spec:
  containers:
  - name: deployer
    image: rayproject/ray:2.47.1-py311-gpu
    command: ["/bin/bash", "-c"]
    args:
    - |
      echo "📦 Installing dependencies..."
      pip install torch==2.1.0 transformers==4.36.0 datasets==2.16.0 \
                 accelerate==0.25.0 mlflow==2.9.2 wandb aim tensorboard \
                 einops scipy omegaconf pydantic sentencepiece tiktoken \
                 boto3 pyarrow
      
      echo "🚀 Starting Stage 1 training..."
      cd /home/ray/sedd
      python train.py --config configs/sedd_exercism_production.yaml
    volumeMounts:
    - name: code
      mountPath: /home/ray/sedd
    env:
    - name: RAY_ADDRESS
      value: "ray://sedd-ray-cluster-head-svc:10001"
    - name: MLFLOW_TRACKING_URI
      value: "http://mlflow-server.mlflow.svc.cluster.local:5000"
    - name: MLFLOW_S3_ENDPOINT_URL
      value: "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
    - name: AWS_ACCESS_KEY_ID
      value: "any"
    - name: AWS_SECRET_ACCESS_KEY
      value: "any"
    - name: PYTHONUNBUFFERED
      value: "1"
    resources:
      requests:
        cpu: 2
        memory: 4Gi
      limits:
        cpu: 4
        memory: 8Gi
  volumes:
  - name: code
    hostPath:
      path: /tmp/sedd-code
      type: DirectoryOrCreate
  restartPolicy: Never
EOF

# Wait for pod to be created
sleep 2

# Copy code to the cluster node
echo "📋 Creating code archive..."
cd /home/user/development/diffusion_model
tar -czf /tmp/sedd-code.tar.gz \
    --exclude="__pycache__" \
    --exclude="*.pyc" \
    --exclude=".git" \
    --exclude="*.pth" \
    --exclude="*.bin" \
    src configs train.py setup.py

echo "📤 Copying code to cluster..."
# Copy to the k3s node
scp /tmp/sedd-code.tar.gz <user>@<gpu-host>:/tmp/

# Extract on the node
ssh <user>@<gpu-host> "sudo mkdir -p /tmp/sedd-code && sudo tar -xzf /tmp/sedd-code.tar.gz -C /tmp/sedd-code"

echo "🔍 Following training logs..."
kubectl logs -f sedd-code-deployer -n ray-cluster

# Cleanup
kubectl delete pod sedd-code-deployer -n ray-cluster --grace-period=0 --force || true
rm -f /tmp/sedd-code.tar.gz