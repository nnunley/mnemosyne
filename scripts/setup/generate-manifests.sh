#!/usr/bin/env bash
# Generate Kubernetes manifests with environment variables

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

OUTPUT_DIR="${1:-generated-manifests}"
mkdir -p "$OUTPUT_DIR"

echo "📝 Generating Kubernetes manifests with environment variables"
echo "==========================================================="

# Generate Ray cluster manifest
cat > "$OUTPUT_DIR/ray-cluster.yaml" << EOF
apiVersion: v1
kind: Namespace
metadata:
  name: ${RAY_NAMESPACE}
---
apiVersion: v1
kind: ConfigMap
metadata:
  name: cluster-config
  namespace: ${RAY_NAMESPACE}
data:
  RAY_HEAD_SERVICE: "${RAY_HEAD_SERVICE}"
  RAY_CLIENT_PORT: "${RAY_CLIENT_PORT}"
  RAY_ADDRESS: "ray://${RAY_HEAD_SERVICE}:${RAY_CLIENT_PORT}"
  MINIO_ENDPOINT: "${MINIO_ENDPOINT}"
  MINIO_ACCESS_KEY: "${MINIO_ACCESS_KEY}"
  MINIO_SECRET_KEY: "${MINIO_SECRET_KEY}"
  REDIS_ENDPOINT: "${REDIS_ENDPOINT}"
  PYTHONPATH: "${PYTHONPATH}"
---
apiVersion: v1
kind: Service
metadata:
  name: ${RAY_HEAD_SERVICE}
  namespace: ${RAY_NAMESPACE}
spec:
  selector:
    app: ray-head
  ports:
  - name: client
    port: 10001
    nodePort: ${RAY_CLIENT_PORT}
  - name: dashboard
    port: 8265
    nodePort: ${RAY_DASHBOARD_PORT}
  - name: redis
    port: 6379
    nodePort: ${RAY_REDIS_PORT}
  type: NodePort
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ray-head
  namespace: ${RAY_NAMESPACE}
spec:
  replicas: 1
  selector:
    matchLabels:
      app: ray-head
  template:
    metadata:
      labels:
        app: ray-head
    spec:
      containers:
      - name: ray-head
        image: ${REGISTRY_IMAGE_FULL}
        imagePullPolicy: IfNotPresent
        envFrom:
        - configMapRef:
            name: cluster-config
        ports:
        - containerPort: 6379
        - containerPort: 8265
        - containerPort: 10001
        command:
        - /bin/bash
        - -c
        - |
          ray start --head --dashboard-host=0.0.0.0 --dashboard-port=8265 --port=6379
          tail -f /dev/null
EOF

echo "✅ Generated manifests in: $OUTPUT_DIR"
echo ""
echo "📋 Files created:"
ls -la "$OUTPUT_DIR"
echo ""
echo "🚀 To deploy:"
echo "  kubectl apply -f $OUTPUT_DIR/"
