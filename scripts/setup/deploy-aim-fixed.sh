#!/usr/bin/env bash
# Deploy Aim with emptyDir volume

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🚀 Deploying Aim Experiment Tracking (Fixed)"
echo "=========================================="
echo ""

# Set kubeconfig
export KUBECONFIG=~/.kube/microk8s-config

# Deploy Aim server with emptyDir
cat << EOF | kubectl apply -f -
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
        env:
        - name: AIM_UI_BASE_PATH
          value: "/"
        - name: AIM_LOG_LEVEL
          value: "INFO"
        volumeMounts:
        - name: aim-data
          mountPath: /opt/aim
        command: ["aim", "server", "--host", "0.0.0.0", "--port", "43800", "--repo", "/opt/aim"]
      volumes:
      - name: aim-data
        emptyDir: {}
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
