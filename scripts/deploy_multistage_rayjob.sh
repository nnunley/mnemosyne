#!/bin/bash
set -e

echo "🚀 Deploying Multi-Stage Training RayJob to Existing Cluster"

# Check if existing Ray cluster is ready
echo "📊 Checking existing Ray cluster status..."
kubectl get raycluster sedd-ray-cluster -n ray-cluster -o jsonpath='{.status.state}' | grep -q "ready" || {
    echo "❌ Existing Ray cluster not ready. Please ensure sedd-ray-cluster is running."
    exit 1
}

echo "✅ Using existing Ray cluster: sedd-ray-cluster"

# Create RayJob that submits to existing cluster
echo "📚 Deploying multi-stage training job to existing cluster..."

cat <<EOF | kubectl apply -f -
apiVersion: ray.io/v1
kind: RayJob
metadata:
  name: multistage-training-$(date +%Y%m%d-%H%M%S)
  namespace: ray-cluster
spec:
  # Use existing cluster
  rayClusterRef:
    name: sedd-ray-cluster
    namespace: ray-cluster
  entrypoint: python train.py --mode=ray --config=configs/stage1_smollm_schedule.yaml.j2 --environment=cluster --steps=1000
  runtimeEnvYAML: |
    working_dir: "."
    pip:
      - torch>=2.0.0
      - transformers>=4.30.0
      - datasets>=2.14.0
      - numpy
      - tqdm
      - mlflow
      - einops
      - jinja2
      - pydantic>=2.0.0
    env_vars:
      PYTHONPATH: "/home/ray:\$PYTHONPATH"
      MLFLOW_TRACKING_URI: "http://mlflow-server.mlflow.svc.cluster.local:5000"
      MLFLOW_S3_ENDPOINT_URL: "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
      AWS_ACCESS_KEY_ID: "any"
      AWS_SECRET_ACCESS_KEY: "any"
  shutdownAfterJobFinishes: false
  ttlSecondsAfterFinished: 3600
EOF

echo "✅ Multi-stage training job deployed to existing cluster!"
echo ""
echo "📊 Monitor progress:"
echo "  Ray Dashboard: http://<gpu-host>:31011"
echo "  MLflow: http://<gpu-host>:30500"
echo "  Grafana: http://<gpu-host>:30301"
echo ""
echo "📝 Check job status:"
echo "  kubectl get rayjob -n ray-cluster"
echo "  kubectl logs -f -l ray.io/cluster=sedd-ray-cluster -n ray-cluster"
