#!/usr/bin/env bash
# Deploy Aim for experiment tracking

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🚀 Deploying Aim Experiment Tracking"
echo "===================================="
echo ""

# Set kubeconfig
export KUBECONFIG=~/.kube/microk8s-config

# Create namespace if not exists
kubectl create namespace aim-tracking --dry-run=client -o yaml | kubectl apply -f -

# Create PVC for Aim data persistence (using SeaweedFS if available)
cat << EOF | kubectl apply -f -
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: aim-data
  namespace: aim-tracking
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 10Gi
---
apiVersion: v1
kind: ConfigMap
metadata:
  name: aim-config
  namespace: aim-tracking
data:
  AIM_UI_BASE_PATH: "/"
  AIM_LOG_LEVEL: "INFO"
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: aim-server
  namespace: aim-tracking
spec:
  replicas: 1
  selector:
    matchLabels:
      app: aim-server
  template:
    metadata:
      labels:
        app: aim-server
    spec:
      containers:
      - name: aim
        image: aimstack/aim:latest
        ports:
        - containerPort: 43800
          name: aim-ui
        - containerPort: 53800
          name: aim-tracking
        envFrom:
        - configMapRef:
            name: aim-config
        volumeMounts:
        - name: aim-data
          mountPath: /opt/aim
        command: ["aim", "server", "--host", "0.0.0.0", "--port", "43800", "--repo", "/opt/aim"]
      volumes:
      - name: aim-data
        persistentVolumeClaim:
          claimName: aim-data
---
apiVersion: v1
kind: Service
metadata:
  name: aim-server
  namespace: aim-tracking
spec:
  type: NodePort
  ports:
  - port: 43800
    targetPort: 43800
    nodePort: 30480
    name: aim-ui
  - port: 53800
    targetPort: 53800
    nodePort: 30580
    name: aim-tracking
  selector:
    app: aim-server
EOF

# Deploy Aim SDK integration helper
cat << EOF | kubectl apply -f -
apiVersion: v1
kind: ConfigMap
metadata:
  name: aim-integration
  namespace: ray-cluster
data:
  aim_logger.py: |
    """Aim integration for Ray training"""
    import os
    from aim import Run

    class AimLogger:
        def __init__(self, experiment_name="default", repo_url=None):
            # Use service discovery if in cluster
            if not repo_url:
                repo_url = os.getenv("AIM_REPO_URL", "aim://aim-server.aim-tracking.svc.cluster.local:53800")

            self.run = Run(
                repo=repo_url,
                experiment=experiment_name
            )

        def log_metrics(self, metrics_dict, step=None):
            """Log metrics to Aim"""
            for key, value in metrics_dict.items():
                if isinstance(value, (int, float)):
                    self.run.track(value, name=key, step=step)

        def log_params(self, params_dict):
            """Log parameters to Aim"""
            for key, value in params_dict.items():
                self.run[key] = value

        def finalize(self):
            """Close the Aim run"""
            self.run.close()

    # Make it available globally
    def get_aim_logger(experiment_name="default"):
        return AimLogger(experiment_name)
EOF

# Create a simple Python script to verify Aim connectivity
cat << EOF | kubectl apply -f -
apiVersion: v1
kind: ConfigMap
metadata:
  name: test-aim-script
  namespace: ray-cluster
data:
  test_aim.py: |
    #!/usr/bin/env python3
    """Test Aim connectivity from Ray cluster"""

    import sys
    import time
    import numpy as np

    # Try to connect to Aim
    try:
        from aim import Run

        # Connect to Aim server
        run = Run(
            repo="aim://aim-server.aim-tracking.svc.cluster.local:53800",
            experiment="test-connection"
        )

        # Log some test metrics
        for i in range(10):
            run.track(np.random.random(), name="test_metric", step=i)
            run.track(2.5 - i * 0.1, name="loss", step=i)
            time.sleep(0.5)

        run.close()
        print("✅ Successfully connected to Aim and logged metrics!")

    except Exception as e:
        print(f"❌ Failed to connect to Aim: {e}")
        sys.exit(1)
EOF

echo ""
echo "⏳ Waiting for Aim server to be ready..."
kubectl wait --for=condition=available deployment/aim-server -n aim-tracking --timeout=120s

echo ""
echo "✅ Aim deployed successfully!"
echo ""
echo "📊 Access Points:"
echo "  - Aim UI: http://${LINUX_HOST}:30480"
echo "  - Aim Tracking API: aim://${LINUX_HOST}:30580"
echo ""
echo "🔧 Usage in Training Scripts:"
echo '```python'
echo 'from aim import Run'
echo ''
echo '# Connect to Aim server'
echo 'run = Run('
echo '    repo="aim://aim-server.aim-tracking.svc.cluster.local:53800",'
echo '    experiment="my-experiment"'
echo ')'
echo ''
echo '# Log metrics'
echo 'run.track(loss, name="loss", step=step)'
echo 'run.track(accuracy, name="accuracy", step=step)'
echo ''
echo '# Log hyperparameters'
echo 'run["learning_rate"] = 0.001'
echo 'run["batch_size"] = 32'
echo '```'
echo ""
echo "🧪 To test Aim connectivity:"
echo "kubectl exec -n ray-cluster \$(kubectl get pods -n ray-cluster -l ray.io/node-type=head -o name | head -1) -- pip install aim && python /app/test_aim.py"
