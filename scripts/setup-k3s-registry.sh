#!/bin/bash
# Setup K3s embedded registry with NAS delegation

set -e

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Configuration
K3S_NODE="<gpu-host>"
NAS_IP="<nas-host>"

log_info "Setting up K3s embedded registry with NAS delegation"

# Create K3s registry configuration
cat > /tmp/k3s-registries.yaml << EOF
mirrors:
  # K3s embedded registry as primary
  "localhost:5000":
    endpoint:
      - "http://localhost:5000"
  
  # Cluster access to embedded registry
  "${K3S_NODE}:5000":
    endpoint:
      - "http://${K3S_NODE}:5000"
  
  # Docker Hub delegation (first try embedded, then NAS)
  "docker.io":
    endpoint:
      - "http://localhost:5000"
      - "http://${NAS_IP}:5200"

configs:
  "localhost:5000":
    tls:
      insecure_skip_verify: true
  
  "${K3S_NODE}:5000":
    tls:
      insecure_skip_verify: true
  
  "${NAS_IP}:5100":
    tls:
      insecure_skip_verify: true
  
  "${NAS_IP}:5200":
    tls:
      insecure_skip_verify: true
EOF

log_info "Created registry configuration"

# Deploy registry proxy service in cluster
log_info "Deploying registry proxy service..."

cat << EOF | kubectl apply -f -
apiVersion: apps/v1
kind: Deployment
metadata:
  name: k3s-registry
  namespace: kube-system
  labels:
    app: k3s-registry
spec:
  replicas: 1
  selector:
    matchLabels:
      app: k3s-registry
  template:
    metadata:
      labels:
        app: k3s-registry
    spec:
      containers:
      - name: registry
        image: registry:2
        ports:
        - containerPort: 5000
          name: registry
        env:
        - name: REGISTRY_HTTP_ADDR
          value: "0.0.0.0:5000"
        - name: REGISTRY_STORAGE_FILESYSTEM_ROOTDIRECTORY
          value: /var/lib/registry
        - name: REGISTRY_PROXY_REMOTEURL
          value: "http://${NAS_IP}:5100"
        - name: REGISTRY_PROXY_TTL
          value: "168h"
        volumeMounts:
        - name: registry-storage
          mountPath: /var/lib/registry
        resources:
          requests:
            memory: "256Mi"
            cpu: "100m"
          limits:
            memory: "512Mi"
            cpu: "200m"
      volumes:
      - name: registry-storage
        hostPath:
          path: /var/lib/k3s-registry
          type: DirectoryOrCreate
      nodeSelector:
        node-role.kubernetes.io/master: "true"

---
apiVersion: v1
kind: Service
metadata:
  name: k3s-registry
  namespace: kube-system
  labels:
    app: k3s-registry
spec:
  type: NodePort
  selector:
    app: k3s-registry
  ports:
  - name: registry
    port: 5000
    targetPort: 5000
    nodePort: 30000
    protocol: TCP

---
# Service for cluster-internal access
apiVersion: v1
kind: Service
metadata:
  name: k3s-registry-internal
  namespace: kube-system
  labels:
    app: k3s-registry
spec:
  type: ClusterIP
  selector:
    app: k3s-registry
  ports:
  - name: registry
    port: 5000
    targetPort: 5000
EOF

# Wait for registry to be ready
log_info "Waiting for registry to be ready..."
kubectl wait --for=condition=available deployment/k3s-registry -n kube-system --timeout=120s

# Test registry connectivity
log_info "Testing registry connectivity..."
if kubectl run registry-test --rm -i --image=busybox --restart=Never -- sh -c "wget -qO- http://k3s-registry.kube-system.svc.cluster.local:5000/v2/ 2>/dev/null | grep '{}'" > /dev/null; then
    log_success "Registry is accessible from within cluster"
else
    log_error "Registry not accessible from cluster"
    exit 1
fi

# Test external access
if curl -s http://${K3S_NODE}:30000/v2/ | grep -q '{}'; then
    log_success "Registry is accessible externally at ${K3S_NODE}:30000"
else
    log_warning "Registry not accessible externally"
fi

log_success "K3s registry setup complete!"
log_info "Registry endpoints:"
log_info "  Internal: k3s-registry.kube-system.svc.cluster.local:5000"
log_info "  External: ${K3S_NODE}:30000"
log_info "  Node-local: localhost:5000 (on K3s node)"
log_info ""
log_info "Next steps:"
log_info "1. Update build scripts to use ${K3S_NODE}:30000"
log_info "2. Copy registries.yaml to K3s node: /etc/rancher/k3s/registries.yaml"
log_info "3. Restart K3s service to apply registry config"