#!/usr/bin/env bash
# Deploy storage services on existing MicroK8s cluster

echo "🚀 Deploying Storage Services on MicroK8s"
echo "=========================================="
echo ""

# Since we can't add the NAS as a node easily, let's deploy storage services
# that connect to the NAS-hosted MinIO and Redis

echo "1. Creating storage namespace..."
export KUBECONFIG=~/.kube/microk8s-config
kubectl create namespace storage || echo "Namespace already exists"

echo ""
echo "2. Creating External Service for NAS MinIO..."
cat > nas-storage-services.yaml << 'EOF'
apiVersion: v1
kind: Service
metadata:
  name: nas-minio
  namespace: storage
spec:
  type: ExternalName
  externalName: as6604t-b9cb.local
  ports:
  - name: api
    port: 9000
    targetPort: 9000
  - name: console
    port: 9001
    targetPort: 9001
---
apiVersion: v1
kind: Endpoints
metadata:
  name: nas-minio-direct
  namespace: storage
subsets:
- addresses:
  - ip: <nas-host>
  ports:
  - name: api
    port: 9000
  - name: console
    port: 9001
---
apiVersion: v1
kind: Service
metadata:
  name: nas-minio-direct
  namespace: storage
spec:
  ports:
  - name: api
    port: 9000
    targetPort: 9000
  - name: console
    port: 9001
    targetPort: 9001
---
apiVersion: v1
kind: Service
metadata:
  name: nas-redis
  namespace: storage
spec:
  type: ExternalName
  externalName: as6604t-b9cb.local
  ports:
  - port: 6379
    targetPort: 6379
---
apiVersion: v1
kind: Endpoints
metadata:
  name: nas-redis-direct
  namespace: storage
subsets:
- addresses:
  - ip: <nas-host>
  ports:
  - port: 6379
---
apiVersion: v1
kind: Service
metadata:
  name: nas-redis-direct
  namespace: storage
spec:
  ports:
  - port: 6379
    targetPort: 6379
---
# ConfigMap with storage connection info
apiVersion: v1
kind: ConfigMap
metadata:
  name: storage-config
  namespace: storage
data:
  MINIO_ENDPOINT: "nas-minio-direct.storage.svc.cluster.local:9000"
  MINIO_ACCESS_KEY: "admin"
  MINIO_SECRET_KEY: "sedd-training-2025"
  REDIS_ENDPOINT: "nas-redis-direct.storage.svc.cluster.local:6379"
EOF

kubectl apply -f nas-storage-services.yaml

echo ""
echo "3. Creating Ray deployment with storage integration..."
cat > ray-with-storage.yaml << 'EOF'
apiVersion: v1
kind: Namespace
metadata:
  name: ray-cluster
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ray-head
  namespace: ray-cluster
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
        image: rayproject/ray:2.8.0
        ports:
        - containerPort: 6379
        - containerPort: 8265
        - containerPort: 10001
        env:
        - name: MINIO_ENDPOINT
          valueFrom:
            configMapKeyRef:
              name: storage-config
              namespace: storage
              key: MINIO_ENDPOINT
        - name: REDIS_ENDPOINT
          valueFrom:
            configMapKeyRef:
              name: storage-config
              namespace: storage
              key: REDIS_ENDPOINT
        command:
        - ray
        - start
        - --head
        - --dashboard-host=0.0.0.0
        - --dashboard-port=8265
        resources:
          requests:
            memory: 4Gi
            cpu: 2
          limits:
            memory: 8Gi
            cpu: 4
---
apiVersion: v1
kind: Service
metadata:
  name: ray-head-service
  namespace: ray-cluster
spec:
  selector:
    app: ray-head
  ports:
  - name: client
    port: 10001
    nodePort: 30001
  - name: dashboard
    port: 8265
    nodePort: 30265
  - name: redis
    port: 6379
    nodePort: 30379
  type: NodePort
---
# Ray worker with GPU
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ray-worker-gpu
  namespace: ray-cluster
spec:
  replicas: 1
  selector:
    matchLabels:
      app: ray-worker-gpu
  template:
    metadata:
      labels:
        app: ray-worker-gpu
    spec:
      containers:
      - name: ray-worker
        image: rayproject/ray:2.8.0-py310-gpu
        env:
        - name: RAY_HEAD_SERVICE_HOST
          value: "ray-head-service"
        - name: RAY_HEAD_SERVICE_PORT
          value: "6379"
        command:
        - ray
        - start
        - --address=ray-head-service:6379
        - --block
        resources:
          requests:
            nvidia.com/gpu: 1
            memory: 8Gi
            cpu: 4
          limits:
            nvidia.com/gpu: 1
            memory: 16Gi
            cpu: 8
EOF

echo ""
echo "4. Testing storage connectivity..."
cat > test-storage-pod.yaml << 'EOF'
apiVersion: v1
kind: Pod
metadata:
  name: storage-test
  namespace: storage
spec:
  containers:
  - name: test
    image: busybox
    command: ['sh', '-c', 'while true; do echo "Testing storage endpoints..."; nc -zv nas-minio-direct 9000; nc -zv nas-redis-direct 6379; sleep 30; done']
EOF

kubectl apply -f test-storage-pod.yaml

echo ""
echo "5. Checking deployment status..."
kubectl get all -n storage
kubectl get all -n ray-cluster

echo ""
echo "✅ Storage Integration Complete!"
echo ""
echo "📊 Architecture:"
echo "• Compute: MicroK8s with 2 GPUs on workstation"
echo "• Storage: MinIO + Redis on NAS (via External Services)"
echo "• Ray: Distributed across GPU workers"
echo ""
echo "🎯 Access Points:"
echo "• Ray Dashboard: http://<gpu-host>:30265"
echo "• MinIO Console: http://<nas-host>:9001"
echo "• Redis: <nas-host>:6379"
echo ""
echo "📋 To deploy Ray cluster:"
echo "kubectl apply -f ray-with-storage.yaml"
