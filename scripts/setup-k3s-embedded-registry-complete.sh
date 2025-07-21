#!/bin/bash
# Setup K3s embedded registry with pull-through caching

echo "🚀 K3s Embedded Registry with Pull-Through Cache Setup"
echo "==================================================="
echo ""
echo "This configures K3s to:"
echo "1. Enable its embedded registry"
echo "2. Configure it as a pull-through cache for Docker Hub"
echo "3. Allow pushing custom images to the same registry"
echo ""
echo "Run these commands on the K3s node (<gpu-host>):"
echo ""
cat <<'SCRIPT'
# Step 1: Enable K3s embedded registry
echo "📦 Enabling K3s embedded registry..."
sudo mkdir -p /etc/rancher/k3s

# Create registry configuration with pull-through cache
sudo tee /etc/rancher/k3s/registries.yaml <<'EOF'
# K3s embedded registry configuration
# This enables both local push/pull AND pull-through caching

mirrors:
  # All Docker Hub images use embedded registry as cache
  "docker.io":
    endpoint:
      - "http://127.0.0.1:5000"
  
  # Local registry access from within cluster
  "k3s-registry.local:5000":
    endpoint:
      - "http://127.0.0.1:5000"
  
  # External access to registry (from outside cluster)
  "<gpu-host>:5000":
    endpoint:
      - "http://<gpu-host>:5000"

configs:
  # Local registry config
  "127.0.0.1:5000":
    tls:
      insecure_skip_verify: true
  
  "k3s-registry.local:5000":
    tls:
      insecure_skip_verify: true
  
  "<gpu-host>:5000":
    tls:
      insecure_skip_verify: true
EOF

# Step 2: Create K3s registry deployment with pull-through config
echo ""
echo "🔧 Creating K3s registry deployment..."
sudo tee /var/lib/rancher/k3s/server/manifests/registry.yaml <<'EOF'
---
apiVersion: v1
kind: Namespace
metadata:
  name: kube-system
---
apiVersion: v1
kind: ConfigMap
metadata:
  name: k3s-registry-config
  namespace: kube-system
data:
  config.yml: |
    version: 0.1
    log:
      fields:
        service: k3s-registry
    storage:
      cache:
        blobdescriptor: inmemory
      filesystem:
        rootdirectory: /var/lib/registry
      delete:
        enabled: true
    http:
      addr: :5000
      headers:
        X-Content-Type-Options: [nosniff]
        Access-Control-Allow-Origin: ["*"]
        Access-Control-Allow-Methods: ["HEAD","GET","OPTIONS","DELETE","PUT","POST"]
        Access-Control-Allow-Headers: ["Authorization","Accept","Content-Type"]
    health:
      storagedriver:
        enabled: true
        interval: 10s
        threshold: 3
    proxy:
      remoteurl: https://registry-1.docker.io
      ttl: 168h
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: k3s-registry-pvc
  namespace: kube-system
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 100Gi
  storageClassName: local-path
---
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
        volumeMounts:
        - name: registry-storage
          mountPath: /var/lib/registry
        - name: registry-config
          mountPath: /etc/docker/registry
          readOnly: true
        env:
        - name: REGISTRY_HTTP_ADDR
          value: ":5000"
        resources:
          requests:
            memory: "256Mi"
            cpu: "100m"
          limits:
            memory: "2Gi"
            cpu: "1000m"
      volumes:
      - name: registry-storage
        persistentVolumeClaim:
          claimName: k3s-registry-pvc
      - name: registry-config
        configMap:
          name: k3s-registry-config
---
apiVersion: v1
kind: Service
metadata:
  name: k3s-registry
  namespace: kube-system
spec:
  selector:
    app: k3s-registry
  ports:
  - port: 5000
    targetPort: 5000
---
# Make registry accessible cluster-wide
apiVersion: v1
kind: Service
metadata:
  name: k3s-registry-nodeport
  namespace: kube-system
spec:
  type: NodePort
  selector:
    app: k3s-registry
  ports:
  - port: 5000
    targetPort: 5000
    nodePort: 30500
EOF

# Step 3: Configure K3s to use the registry
echo ""
echo "🔄 Restarting K3s to apply configuration..."
sudo systemctl restart k3s

# Wait for K3s and registry to be ready
echo "⏳ Waiting for services to start..."
sleep 30

# Step 4: Add registry DNS entry for cluster
echo ""
echo "📝 Adding registry DNS entry..."
kubectl apply -f - <<'DNSEOF'
apiVersion: v1
kind: ConfigMap
metadata:
  name: coredns-custom
  namespace: kube-system
data:
  registry.server: |
    k3s-registry.local:5000 {
      hosts {
        <gpu-host> k3s-registry.local
      }
    }
DNSEOF

# Restart CoreDNS to pick up changes
kubectl rollout restart deployment/coredns -n kube-system

# Step 5: Test the setup
echo ""
echo "🧪 Testing registry setup..."

# Test 1: Registry health
echo "1. Checking registry health:"
curl -s http://localhost:5000/v2/ && echo "✅ Registry is healthy" || echo "❌ Registry not responding"

# Test 2: Pull through cache
echo ""
echo "2. Testing pull-through cache:"
sudo k3s crictl pull hello-world:latest
curl -s http://localhost:5000/v2/_catalog | jq '.'

# Test 3: Push custom image
echo ""
echo "3. Testing custom image push:"
# Tag and push a test image
sudo k3s ctr images pull docker.io/library/alpine:latest
sudo k3s ctr images tag docker.io/library/alpine:latest k3s-registry.local:5000/test/alpine:latest
sudo k3s ctr images push --plain-http k3s-registry.local:5000/test/alpine:latest

echo ""
echo "✅ K3s embedded registry setup complete!"
SCRIPT

echo ""
echo "📌 Usage:"
echo "--------"
echo "1. From within K3s cluster:"
echo "   - Pull Docker Hub images: Automatic via pull-through cache"
echo "   - Push custom images: k3s-registry.local:5000/myimage:tag"
echo ""
echo "2. From outside cluster:"
echo "   - Push: docker push <gpu-host>:30500/myimage:tag"
echo "   - Pull: docker pull <gpu-host>:30500/myimage:tag"
echo ""
echo "3. For Ray cluster:"
echo "   - Use image: k3s-registry.local:5000/ray-ml-sedd:latest"
echo "   - Or continue using: rayproject/ray:2.47.1-py311-gpu (cached automatically)"
echo ""
echo "Benefits:"
echo "- Single registry for everything"
echo "- Automatic caching of all Docker Hub images"
echo "- No need to change existing manifests"
echo "- Works with K3s's containerd natively"
echo "- Persistent storage with local-path"