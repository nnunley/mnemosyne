#!/usr/bin/env bash
# Deploy MLflow for experiment tracking and model registry

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🚀 Deploying MLflow ML Platform"
echo "================================"
echo ""

# Set kubeconfig
export KUBECONFIG=~/.kube/microk8s-config

# Create namespace
kubectl create namespace mlflow --dry-run=client -o yaml | kubectl apply -f -

# Create MLflow backend store using PostgreSQL
cat << EOF | kubectl apply -f -
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: postgres-data
  namespace: mlflow
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 5Gi
---
apiVersion: v1
kind: ConfigMap
metadata:
  name: postgres-config
  namespace: mlflow
data:
  POSTGRES_DB: mlflow
  POSTGRES_USER: mlflow
  POSTGRES_PASSWORD: mlflow123
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: postgres
  namespace: mlflow
spec:
  replicas: 1
  selector:
    matchLabels:
      app: postgres
  template:
    metadata:
      labels:
        app: postgres
    spec:
      containers:
      - name: postgres
        image: postgres:14
        ports:
        - containerPort: 5432
        envFrom:
        - configMapRef:
            name: postgres-config
        volumeMounts:
        - name: postgres-data
          mountPath: /var/lib/postgresql/data
      volumes:
      - name: postgres-data
        persistentVolumeClaim:
          claimName: postgres-data
---
apiVersion: v1
kind: Service
metadata:
  name: postgres
  namespace: mlflow
spec:
  ports:
  - port: 5432
    targetPort: 5432
  selector:
    app: postgres
EOF

# Deploy MLflow server with SeaweedFS artifact store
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
  MLFLOW_BACKEND_STORE_URI: "postgresql://mlflow:mlflow123@postgres:5432/mlflow"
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
      initContainers:
      - name: wait-for-postgres
        image: busybox:1.28
        command: ['sh', '-c', 'until nc -z postgres 5432; do echo waiting for postgres; sleep 2; done']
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
          pip install mlflow[extras] psycopg2-binary boto3
          # Initialize database
          mlflow db upgrade \$MLFLOW_BACKEND_STORE_URI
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

# Create MLflow integration helper
cat << EOF | kubectl apply -f -
apiVersion: v1
kind: ConfigMap
metadata:
  name: mlflow-integration
  namespace: ray-cluster
data:
  mlflow_logger.py: |
    """MLflow integration for Ray training"""
    import os
    import mlflow
    from mlflow.tracking import MlflowClient

    class MLflowLogger:
        def __init__(self, experiment_name="default", tracking_uri=None):
            # Use service discovery if in cluster
            if not tracking_uri:
                tracking_uri = os.getenv("MLFLOW_TRACKING_URI",
                    "http://mlflow-server.mlflow.svc.cluster.local:5000")

            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment_name)

            # Configure S3 for artifacts
            os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
            os.environ["AWS_ACCESS_KEY_ID"] = "any"
            os.environ["AWS_SECRET_ACCESS_KEY"] = "any"

            self.run = mlflow.start_run()
            self.client = MlflowClient(tracking_uri)

        def log_metrics(self, metrics_dict, step=None):
            """Log metrics to MLflow"""
            for key, value in metrics_dict.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(key, value, step=step)

        def log_params(self, params_dict):
            """Log parameters to MLflow"""
            mlflow.log_params(params_dict)

        def log_model(self, model, model_name):
            """Log model to MLflow"""
            mlflow.pytorch.log_model(model, model_name)

        def finalize(self):
            """End the MLflow run"""
            mlflow.end_run()

    # Make it available globally
    def get_mlflow_logger(experiment_name="default"):
        return MLflowLogger(experiment_name)
EOF

# Create comparison test script
cat << EOF | kubectl apply -f -
apiVersion: v1
kind: ConfigMap
metadata:
  name: test-tracking-systems
  namespace: ray-cluster
data:
  test_all_tracking.py: |
    #!/usr/bin/env python3
    """Test all three tracking systems: Aim, MLflow, and custom metrics"""

    import time
    import numpy as np
    import sys

    print("🧪 Testing all tracking systems...")

    # Test 1: Custom SeaweedFS metrics
    print("\n1️⃣ Testing SeaweedFS storage...")
    try:
        sys.path.append('/app')
        from infrastructure.seaweedfs_storage import SeaweedFSStorage
        storage = SeaweedFSStorage()
        test_metrics = {"test": "seaweedfs", "value": 123}
        storage.save_metrics(test_metrics, "test-comparison")
        print("✅ SeaweedFS storage working!")
    except Exception as e:
        print(f"❌ SeaweedFS failed: {e}")

    # Test 2: Aim
    print("\n2️⃣ Testing Aim...")
    try:
        from aim import Run
        run = Run(
            repo="aim://aim-server.aim-tracking.svc.cluster.local:53800",
            experiment="test-comparison"
        )
        for i in range(5):
            run.track(np.random.random(), name="aim_metric", step=i)
        run.close()
        print("✅ Aim tracking working!")
    except Exception as e:
        print(f"❌ Aim failed: {e}")

    # Test 3: MLflow
    print("\n3️⃣ Testing MLflow...")
    try:
        import mlflow
        import os
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
        os.environ["AWS_ACCESS_KEY_ID"] = "any"
        os.environ["AWS_SECRET_ACCESS_KEY"] = "any"

        mlflow.set_tracking_uri("http://mlflow-server.mlflow.svc.cluster.local:5000")
        mlflow.set_experiment("test-comparison")

        with mlflow.start_run():
            for i in range(5):
                mlflow.log_metric("mlflow_metric", np.random.random(), step=i)
            mlflow.log_param("test_param", "value")
        print("✅ MLflow tracking working!")
    except Exception as e:
        print(f"❌ MLflow failed: {e}")

    print("\n✨ Testing complete! Check the UIs:")
    print("  - Grafana: http://<gpu-host>:30300")
    print("  - Aim: http://<gpu-host>:30480")
    print("  - MLflow: http://<gpu-host>:30500")
EOF

echo ""
echo "⏳ Waiting for MLflow to be ready..."
kubectl wait --for=condition=available deployment/postgres -n mlflow --timeout=120s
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
echo ""
echo "🔧 Quick Start Examples:"
echo ""
echo "Aim:"
echo '  run = Run(repo="aim://aim-server.aim-tracking.svc.cluster.local:53800")'
echo '  run.track(loss, name="loss", step=step)'
echo ""
echo "MLflow:"
echo '  mlflow.set_tracking_uri("http://mlflow-server.mlflow.svc.cluster.local:5000")'
echo '  mlflow.log_metric("loss", loss, step=step)'
echo '  mlflow.pytorch.log_model(model, "model")'
echo ""
echo "🧪 To test all systems:"
echo "kubectl exec -n ray-cluster \$(kubectl get pods -n ray-cluster -l ray.io/node-type=head -o name | head -1) -- pip install aim mlflow boto3 psycopg2-binary && python /app/test_all_tracking.py"
