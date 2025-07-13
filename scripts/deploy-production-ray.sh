#!/usr/bin/env bash
# Deploy production-ready Ray cluster

set -e

# Load cluster configuration
source "$(dirname "$0")/../.env.cluster"

echo "🚀 Deploying Production Ray Cluster"
echo "==================================="
echo ""

# Set kubeconfig
export KUBECONFIG=~/.kube/config-microk8s

# Deploy production Ray cluster with proper configuration
kubectl apply -f - <<EOF
apiVersion: ray.io/v1
kind: RayCluster
metadata:
  name: production-ray-cluster
  namespace: ray-cluster
spec:
  rayVersion: '2.47.1'
  headGroupSpec:
    rayStartParams:
      dashboard-host: '0.0.0.0'
      block: 'true'
      redis-password: ''
    template:
      spec:
        containers:
        - name: ray-head
          image: rayproject/ray:2.47.1-py311
          ports:
          - containerPort: 6379
            name: gcs-server
          - containerPort: 8265
            name: dashboard
          - containerPort: 10001
            name: client
          resources:
            requests:
              cpu: 1
              memory: 2Gi
            limits:
              cpu: 2
              memory: 4Gi
          env:
          - name: RAY_DISABLE_IMPORT_WARNING
            value: "1"
          - name: RAY_DISABLE_PYARROW_WARNINGS
            value: "1"
          volumeMounts:
          - name: ray-logs
            mountPath: /tmp/ray
        volumes:
        - name: ray-logs
          emptyDir: {}
  workerGroupSpecs:
  - replicas: 2
    minReplicas: 1
    maxReplicas: 3
    groupName: cpu-workers
    rayStartParams: {}
    template:
      spec:
        containers:
        - name: ray-worker
          image: rayproject/ray:2.47.1-py311
          resources:
            requests:
              cpu: 1
              memory: 2Gi
            limits:
              cpu: 2
              memory: 4Gi
          env:
          - name: RAY_DISABLE_IMPORT_WARNING
            value: "1"
          - name: RAY_DISABLE_PYARROW_WARNINGS
            value: "1"
          volumeMounts:
          - name: ray-logs
            mountPath: /tmp/ray
        volumes:
        - name: ray-logs
          emptyDir: {}
---
apiVersion: v1
kind: Service
metadata:
  name: production-ray-head
  namespace: ray-cluster
spec:
  type: NodePort
  selector:
    ray.io/cluster: production-ray-cluster
    ray.io/node-type: head
  ports:
  - name: dashboard
    port: 8265
    targetPort: 8265
    nodePort: 30268
  - name: client
    port: 10001
    targetPort: 10001
    nodePort: 30004
  - name: gcs
    port: 6379
    targetPort: 6379
    nodePort: 30380
EOF

echo ""
echo "⏳ Waiting for Ray cluster to be ready..."
sleep 15

echo ""
echo "📊 Ray cluster status:"
kubectl get raycluster -n ray-cluster production-ray-cluster || echo "Cluster starting..."
kubectl get pods -n ray-cluster -l ray.io/cluster=production-ray-cluster || echo "Pods starting..."

echo ""
echo "✅ Production Ray cluster deployment initiated!"
echo "📈 Dashboard: http://${LINUX_HOST}:30268"
echo "🔗 Client URL: ray://${LINUX_HOST}:30004"
echo ""
echo "📝 Environment variables:"
echo "export RAY_CLIENT_URL=ray://${LINUX_HOST}:30004"
echo "export RAY_DASHBOARD_URL=http://${LINUX_HOST}:30268"
