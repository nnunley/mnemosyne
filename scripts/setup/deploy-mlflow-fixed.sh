#!/usr/bin/env bash
# Deploy MLflow with simplified storage

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🚀 Deploying MLflow ML Platform (Simplified)"
echo "==========================================="
echo ""

# Set kubeconfig
export KUBECONFIG=~/.kube/microk8s-config

# Create namespace
kubectl create namespace mlflow --dry-run=client -o yaml | kubectl apply -f -

# Deploy MLflow with SQLite backend and SeaweedFS artifacts
cat << EOF | kubectl apply -f -
apiVersion: v1
kind: ConfigMap
metadata:
  name: mlflow-config
  namespace: mlflow
data:
  MLFLOW_S3_ENDPOINT_URL: "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
  AWS_ACCESS_KEY_ID: "any"
  AWS_SECRET_ACCESS_KEY: "any"
  MLFLOW_BACKEND_STORE_URI: "sqlite:///mlflow/mlflow.db"
  MLFLOW_DEFAULT_ARTIFACT_ROOT: "s3://mlflow-artifacts/"
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: mlflow-server
  namespace: mlflow
spec:
  replicas: 1
  selector:
    matchLabels:
      app: mlflow-server
  template:
    metadata:
      labels:
        app: mlflow-server
    spec:
      containers:
      - name: mlflow
        image: python:3.11-slim
        ports:
        - containerPort: 5000
        envFrom:
        - configMapRef:
            name: mlflow-config
        command:
        - /bin/bash
        - -c
        - |
          pip install mlflow[extras] boto3
          mkdir -p /mlflow
          # Create S3 bucket if needed
          python -c "
          import boto3
          from botocore.client import Config
          s3 = boto3.client('s3',
              endpoint_url='http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333',
              aws_access_key_id='any',
              aws_secret_access_key='any',
              config=Config(signature_version='s3v4')
          )
          try:
              s3.create_bucket(Bucket='mlflow-artifacts')
              print('Created mlflow-artifacts bucket')
          except:
              print('Bucket already exists')
          "
          # Start MLflow server
          mlflow server \
            --backend-store-uri \$MLFLOW_BACKEND_STORE_URI \
            --default-artifact-root \$MLFLOW_DEFAULT_ARTIFACT_ROOT \
            --host 0.0.0.0 \
            --port 5000
        volumeMounts:
        - name: mlflow-data
          mountPath: /mlflow
      volumes:
      - name: mlflow-data
        emptyDir: {}
---
apiVersion: v1
kind: Service
metadata:
  name: mlflow-server
  namespace: mlflow
spec:
  type: NodePort
  ports:
  - port: 5000
    targetPort: 5000
    nodePort: 30500
  selector:
    app: mlflow-server
EOF

echo ""
echo "⏳ Waiting for MLflow to be ready..."
kubectl wait --for=condition=available deployment/mlflow-server -n mlflow --timeout=180s

echo ""
echo "✅ MLflow deployed successfully!"
echo ""
echo "📊 Tracking System Comparison:"
echo ""
echo "| System | URL | Purpose |"
echo "|--------|-----|---------|"
echo "| Grafana | http://${LINUX_HOST}:30300 | Custom dashboards |"
echo "| Aim | http://${LINUX_HOST}:30480 | Beautiful experiment tracking |"
echo "| MLflow | http://${LINUX_HOST}:30500 | Full ML lifecycle + Model Registry |"
