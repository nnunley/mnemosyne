#!/bin/bash
# Start 9-hour training trial with monitoring

set -e

echo "🚀 Starting 9-hour Mnemosyne Training Trial"
echo "=========================================="
echo "Hardware: 2x NVIDIA GPUs (RTX 4070 Ti + RTX 3090)"
echo "Config: configs/smoke_test_config.yaml"
echo ""

# Set KUBECONFIG
export KUBECONFIG=~/.kube/k3s-workstation-config

# 1. Deploy Ray cluster
echo "📦 Deploying Ray cluster..."
cat <<EOF | kubectl apply -f -
apiVersion: ray.io/v1
kind: RayCluster
metadata:
  name: mnemosyne-ray-cluster
  namespace: default
spec:
  rayVersion: '2.47.0'
  headGroupSpec:
    rayStartParams:
      dashboard-host: '0.0.0.0'
      port: '6379'
    replicas: 1
    template:
      spec:
        containers:
        - name: ray-head
          image: rayproject/ray:2.47.0-py311-gpu
          resources:
            requests:
              cpu: 4
              memory: 8Gi
            limits:
              cpu: 4
              memory: 8Gi
          ports:
          - containerPort: 6379
            name: redis
          - containerPort: 8265
            name: dashboard
          - containerPort: 10001
            name: client
  workerGroupSpecs:
  - replicas: 2
    minReplicas: 2
    maxReplicas: 2
    groupName: gpu-workers
    rayStartParams: {}
    template:
      spec:
        containers:
        - name: ray-worker
          image: rayproject/ray:2.47.0-py311-gpu
          resources:
            requests:
              cpu: 8
              memory: 32Gi
              nvidia.com/gpu: 1
            limits:
              cpu: 8
              memory: 32Gi
              nvidia.com/gpu: 1
EOF

# 2. Wait for Ray cluster to be ready
echo "⏳ Waiting for Ray cluster to be ready..."
kubectl wait --for=condition=ready raycluster/mnemosyne-ray-cluster --timeout=600s

# 3. Deploy MLflow
echo "📊 Deploying MLflow tracking server..."
cat <<EOF | kubectl apply -f -
apiVersion: v1
kind: Service
metadata:
  name: mlflow
  namespace: default
spec:
  type: NodePort
  ports:
  - port: 5000
    targetPort: 5000
    nodePort: 30500
  selector:
    app: mlflow
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: mlflow
  namespace: default
spec:
  replicas: 1
  selector:
    matchLabels:
      app: mlflow
  template:
    metadata:
      labels:
        app: mlflow
    spec:
      containers:
      - name: mlflow
        image: python:3.11-slim
        command: ["/bin/bash", "-c"]
        args:
        - |
          pip install mlflow boto3
          mlflow server \
            --host 0.0.0.0 \
            --port 5000 \
            --backend-store-uri sqlite:///mlflow.db \
            --default-artifact-root s3://mlflow/artifacts \
            --serve-artifacts
        env:
        - name: AWS_ACCESS_KEY_ID
          value: "admin"
        - name: AWS_SECRET_ACCESS_KEY
          value: "admin_secret"
        - name: MLFLOW_S3_ENDPOINT_URL
          value: "http://seaweedfs-s3.infrastructure:8333"
        ports:
        - containerPort: 5000
EOF

# 4. Get Ray head service address
echo "🔍 Getting Ray cluster endpoints..."
RAY_HEAD_IP=$(kubectl get service mnemosyne-ray-cluster-head-svc -o jsonpath='{.spec.clusterIP}')
echo "Ray head internal: ray://${RAY_HEAD_IP}:10001"

# 5. Create training job
echo "🚂 Creating training job..."
cat <<EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: mnemosyne-9hour-trial
  namespace: default
spec:
  backoffLimit: 2
  template:
    spec:
      restartPolicy: OnFailure
      containers:
      - name: trainer
        image: python:3.11-slim
        command: ["/bin/bash", "-c"]
        args:
        - |
          # Install dependencies
          apt-get update && apt-get install -y git curl
          pip install --upgrade pip

          # Clone the repo
          git clone https://github.com/yourusername/diffusion_model.git /workspace
          cd /workspace

          # Install project dependencies
          pip install -e .
          pip install ray[default] mlflow aim boto3

          # Configure environment
          export RAY_ADDRESS="ray://${RAY_HEAD_IP}:10001"
          export MLFLOW_TRACKING_URI="http://mlflow:5000"
          export AWS_ACCESS_KEY_ID="admin"
          export AWS_SECRET_ACCESS_KEY="admin_secret"
          export S3_ENDPOINT_URL="http://seaweedfs-s3.infrastructure:8333"

          # Start training
          python scripts/train-smoke-test.py --config configs/smoke_test_config.yaml
        env:
        - name: PYTHONUNBUFFERED
          value: "1"
        resources:
          requests:
            cpu: 2
            memory: 4Gi
          limits:
            cpu: 2
            memory: 4Gi
EOF

echo ""
echo "✅ Training infrastructure deployed!"
echo ""
echo "📊 Access points:"
echo "  - Ray Dashboard: http://<gpu-host>:$(kubectl get service mnemosyne-ray-cluster-head-svc -o jsonpath='{.spec.ports[?(@.name=="dashboard")].nodePort}')"
echo "  - MLflow: http://<gpu-host>:30500"
echo ""
echo "📈 Monitor training:"
echo "  kubectl logs -f job/mnemosyne-9hour-trial"
echo ""
echo "🔍 Check GPU usage:"
echo "  kubectl exec -it deployment/mnemosyne-ray-cluster-worker -- nvidia-smi"
