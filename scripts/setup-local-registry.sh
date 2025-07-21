#!/bin/bash
# Setup local Docker registry and configure K3s to use it

set -e

echo "🔧 Setting up local Docker registry for Ray cluster"
echo "=================================================="

# Configuration
REGISTRY_PORT=5000
REGISTRY_HOST=<gpu-host>
REGISTRY_URL="${REGISTRY_HOST}:${REGISTRY_PORT}"

# Step 1: Deploy local registry
echo ""
echo "📦 Step 1: Deploying local Docker registry..."
cat <<EOF | kubectl --kubeconfig=$HOME/.kube/k3s-workstation-config apply -f -
---
apiVersion: v1
kind: Namespace
metadata:
  name: registry
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: docker-registry
  namespace: registry
spec:
  replicas: 1
  selector:
    matchLabels:
      app: docker-registry
  template:
    metadata:
      labels:
        app: docker-registry
    spec:
      containers:
      - name: registry
        image: registry:2
        ports:
        - containerPort: 5000
        env:
        - name: REGISTRY_HTTP_ADDR
          value: ":5000"
        - name: REGISTRY_STORAGE_FILESYSTEM_ROOTDIRECTORY
          value: "/var/lib/registry"
        volumeMounts:
        - name: registry-storage
          mountPath: /var/lib/registry
        resources:
          requests:
            memory: "256Mi"
            cpu: "100m"
          limits:
            memory: "1Gi"
            cpu: "500m"
      volumes:
      - name: registry-storage
        emptyDir: {}
---
apiVersion: v1
kind: Service
metadata:
  name: docker-registry
  namespace: registry
spec:
  selector:
    app: docker-registry
  ports:
  - port: 5000
    targetPort: 5000
    nodePort: 30555
  type: NodePort
EOF

# Wait for registry to be ready
echo "⏳ Waiting for registry to be ready..."
kubectl --kubeconfig=$HOME/.kube/k3s-workstation-config wait --for=condition=available --timeout=60s deployment/docker-registry -n registry

# Step 2: Configure K3s to use the registry
echo ""
echo "🔧 Step 2: Configuring K3s to use local registry..."
echo ""
echo "⚠️  IMPORTANT: You need to SSH into the K3s node and configure the registry:"
echo ""
echo "ssh <user>@<gpu-host>"
echo ""
echo "Then run these commands on the K3s node:"
echo ""
cat <<'REMOTE_COMMANDS'
# Create K3s registry configuration
sudo mkdir -p /etc/rancher/k3s
sudo tee /etc/rancher/k3s/registries.yaml <<EOF
mirrors:
  docker.io:
    endpoint:
      - "http://<gpu-host>:5000"
  "<gpu-host>:5000":
    endpoint:
      - "http://<gpu-host>:5000"
configs:
  "<gpu-host>:5000":
    auth:
      username: ""
      password: ""
    tls:
      insecure_skip_verify: true
EOF

# Restart K3s to apply the configuration
sudo systemctl restart k3s

# Verify the configuration
sudo k3s crictl info | grep -A 10 registry
REMOTE_COMMANDS

echo ""
echo "📋 Step 3: After configuring K3s, build and push the custom image:"
echo ""
echo "# Option 1: Build locally and push to registry"
echo "docker build -t ray-ml-sedd:latest -f docker/ray-ml/Dockerfile ."
echo "docker tag ray-ml-sedd:latest ${REGISTRY_URL}/ray-ml-sedd:latest"
echo "docker push ${REGISTRY_URL}/ray-ml-sedd:latest"
echo ""
echo "# Option 2: Use the build script"
echo "./scripts/build-ray-ml-image.sh --push"
echo ""
echo "# Option 3: Use Kaniko for in-cluster builds"
echo "./scripts/kaniko-build-ray-ml.sh"

# Step 4: Update Ray cluster to use the registry image
echo ""
echo "📋 Step 4: Update Ray cluster configuration to use ${REGISTRY_URL}/ray-ml-sedd:latest"
echo ""
echo "Edit the Ray cluster manifests to use the registry URL for images."

# Check registry status
echo ""
echo "✅ Registry deployment status:"
kubectl --kubeconfig=$HOME/.kube/k3s-workstation-config get deploy,svc -n registry
echo ""
echo "🌐 Registry is accessible at: http://${REGISTRY_URL}"
echo ""
echo "🔍 Test registry access with: curl http://${REGISTRY_URL}/v2/_catalog"
