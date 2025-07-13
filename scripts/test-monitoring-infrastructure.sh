#!/usr/bin/env bash
# Test monitoring infrastructure connectivity

set -e

# Load cluster configuration
source "$(dirname "$0")/../.env.cluster"

echo "🧪 Testing Monitoring Infrastructure"
echo "==================================="
echo ""

# Set kubeconfig
export KUBECONFIG=~/.kube/microk8s-config

# Test Aim
echo "1️⃣ Testing Aim connectivity..."
kubectl run test-aim --rm -i --restart=Never --image=python:3.11-slim -- bash -c "
pip install aim &> /dev/null
python << 'EOF'
try:
    from aim import Run
    run = Run(repo='aim://aim-server.monitoring.svc.cluster.local:53800', experiment='test')
    run.track(1.0, name='test_metric', step=0)
    run.close()
    print('✅ Aim connection successful!')
except Exception as e:
    print(f'❌ Aim connection failed: {e}')
EOF
"

# Test MLflow
echo ""
echo "2️⃣ Testing MLflow connectivity..."
kubectl run test-mlflow --rm -i --restart=Never --image=python:3.11-slim -- bash -c "
pip install mlflow boto3 &> /dev/null
python << 'EOF'
import os
os.environ['MLFLOW_S3_ENDPOINT_URL'] = 'http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333'
os.environ['AWS_ACCESS_KEY_ID'] = 'any'
os.environ['AWS_SECRET_ACCESS_KEY'] = 'any'

try:
    import mlflow
    mlflow.set_tracking_uri('http://mlflow-server.monitoring.svc.cluster.local:5000')
    mlflow.set_experiment('test')
    with mlflow.start_run():
        mlflow.log_metric('test_metric', 1.0)
    print('✅ MLflow connection successful!')
except Exception as e:
    print(f'❌ MLflow connection failed: {e}')
EOF
"

# Test SeaweedFS
echo ""
echo "3️⃣ Testing SeaweedFS S3 connectivity..."
kubectl run test-seaweedfs --rm -i --restart=Never --image=python:3.11-slim -- bash -c "
pip install boto3 &> /dev/null
python << 'EOF'
import boto3
from botocore.client import Config

try:
    s3 = boto3.client('s3',
        endpoint_url='http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333',
        aws_access_key_id='any',
        aws_secret_access_key='any',
        config=Config(signature_version='s3v4')
    )
    # List buckets
    response = s3.list_buckets()
    print(f'✅ SeaweedFS connection successful! Buckets: {[b[\"Name\"] for b in response.get(\"Buckets\", [])]}')
except Exception as e:
    print(f'❌ SeaweedFS connection failed: {e}')
EOF
"

echo ""
echo "📊 Infrastructure URLs:"
echo "  - Aim UI: http://${LINUX_HOST}:30480"
echo "  - MLflow UI: http://${LINUX_HOST}:30500"
echo "  - Grafana: http://${LINUX_HOST}:30300"
