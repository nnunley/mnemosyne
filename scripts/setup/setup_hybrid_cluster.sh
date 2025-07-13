#!/usr/bin/env bash
# Hybrid MicroK8s + NAS setup for distributed training

echo "🚀 Setting up Hybrid MicroK8s + NAS Cluster"
echo "============================================="
echo ""

echo "🎯 Architecture:"
echo "• MicroK8s (workstation): Compute + 2 GPUs (36GB VRAM)"
echo "• NAS: Storage + coordination services"
echo "• Ray distributed training across both"
echo ""

# Check MicroK8s GPU status
echo "1. Checking MicroK8s GPU readiness..."
ssh <user>@<gpu-host> "
    echo 'GPU operator status:'
    microk8s kubectl get pods -n gpu-operator-resources --field-selector=status.phase=Running | wc -l || echo '0'

    echo 'Node GPU resources:'
    microk8s kubectl describe node ndn | grep -A 5 'nvidia.com/gpu' || echo 'GPU resources not yet available'
"

echo ""
echo "2. Checking NAS storage services..."

# Check existing services or start new ones
ssh <user>@as6604t-b9cb "
    echo 'Checking existing storage services...'

    # Check if MinIO is already running
    if docker ps | grep -q minio; then
        echo '✅ MinIO already running'
        docker ps | grep minio
    else
        echo 'Starting MinIO...'
        # Create data directories
        mkdir -p ~/storage/minio

        # Remove any stopped container
        docker rm minio 2>/dev/null || true

        # Start MinIO
        docker run -d \
            --name minio \
            --restart unless-stopped \
            -p 9000:9000 -p 9001:9001 \
            -v ~/storage/minio:/data \
            -e MINIO_ROOT_USER=admin \
            -e MINIO_ROOT_PASSWORD=sedd-training-2025 \
            quay.io/minio/minio server /data --console-address ':9001'
    fi

    # Check if Redis is already running
    if docker ps | grep -q redis; then
        echo '✅ Redis already running'
        docker ps | grep redis
    else
        echo 'Starting Redis...'
        # Create data directories
        mkdir -p ~/storage/redis

        # Remove any stopped container
        docker rm redis 2>/dev/null || true

        # Start Redis
        docker run -d \
            --name redis \
            --restart unless-stopped \
            -p 6379:6379 \
            -v ~/storage/redis:/data \
            redis:alpine redis-server --appendonly yes
    fi

    echo ''
    echo 'Storage services status:'
    docker ps | grep -E '(minio|redis)'
"

echo ""
echo "3. Creating MicroK8s training deployment..."

# Create Kubernetes manifest for Ray cluster
ssh <user>@<gpu-host> "
cat > ~/ray-cluster.yaml << 'EOF'
apiVersion: v1
kind: Namespace
metadata:
  name: ray-training
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ray-head
  namespace: ray-training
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
        image: rayproject/ray:2.8.0-py310-gpu
        ports:
        - containerPort: 6379
        - containerPort: 8265
        - containerPort: 10001
        env:
        - name: RAY_HEAD_POD_IP
          valueFrom:
            fieldRef:
              fieldPath: status.podIP
        command:
        - ray
        - start
        - --head
        - --dashboard-host=0.0.0.0
        - --dashboard-port=8265
        - --port=6379
        - --redis-password=sedd-ray-cluster
        resources:
          requests:
            nvidia.com/gpu: 1
          limits:
            nvidia.com/gpu: 1
            memory: 16Gi
            cpu: 4
---
apiVersion: v1
kind: Service
metadata:
  name: ray-head-service
  namespace: ray-training
spec:
  selector:
    app: ray-head
  ports:
  - name: ray-client
    port: 10001
    targetPort: 10001
  - name: dashboard
    port: 8265
    targetPort: 8265
  - name: redis
    port: 6379
    targetPort: 6379
  type: NodePort
EOF

echo '✅ Ray cluster manifest created'
"

echo ""
echo "4. Enabling additional MicroK8s addons..."
ssh <user>@<gpu-host> "
    echo 'Enabling storage and ingress...'
    microk8s enable hostpath-storage
    microk8s enable ingress

    echo 'Checking addon status:'
    microk8s status | grep -E '(storage|ingress|gpu|nvidia)'
"

echo ""
echo "✅ Hybrid Cluster Setup Complete!"
echo ""
echo "🎮 Next Steps:"
echo "1. Wait for GPU operator: ./check_gpu_ready.sh"
echo "2. Deploy Ray cluster:    ssh <user>@<gpu-host> 'microk8s kubectl apply -f ~/ray-cluster.yaml'"
echo "3. Check Ray dashboard:   http://<gpu-host>:8265"
echo "4. Run training:          python train_distributed.py --cluster=microk8s"
echo ""
echo "📊 Resources Available:"
echo "• GPUs: 2x NVIDIA (36GB total VRAM)"
echo "• Storage: MinIO on NAS (44TB)"
echo "• Coordination: Redis on NAS"
echo "• Compute: MicroK8s with GPU support"
