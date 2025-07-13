#!/usr/bin/env bash
# Deploy a simple Ray cluster for testing

set -e

# Load cluster configuration
source "$(dirname "$0")/../.env.cluster"

echo "🚀 Deploying Simple Ray Cluster"
echo "=============================="
echo ""

# Set kubeconfig
export KUBECONFIG=~/.kube/microk8s-config

# Deploy simple Ray cluster
kubectl apply -f - <<EOF
apiVersion: ray.io/v1
kind: RayCluster
metadata:
  name: simple-ray-cluster
  namespace: ray-cluster
spec:
  rayVersion: '2.47.1'
  headGroupSpec:
    rayStartParams:
      dashboard-host: '0.0.0.0'
      redis-password: 'test123'
    template:
      spec:
        containers:
        - name: ray-head
          image: ${REGISTRY_URL}/sedd-ray-worker:latest
          env:
          - name: RAY_REDIS_ADDRESS
            value: redis://sedd-redis-service:6379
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
          volumeMounts:
          - name: training-code
            mountPath: /app
        volumes:
        - name: training-code
          configMap:
            name: training-code
  workerGroupSpecs:
  - replicas: 1
    minReplicas: 1
    maxReplicas: 1
    groupName: small-workers
    rayStartParams: {}
    template:
      spec:
        containers:
        - name: ray-worker
          image: ${REGISTRY_URL}/sedd-ray-worker:latest
          resources:
            requests:
              cpu: 1
              memory: 2Gi
            limits:
              cpu: 2
              memory: 4Gi
          volumeMounts:
          - name: training-code
            mountPath: /app
        volumes:
        - name: training-code
          configMap:
            name: training-code
---
apiVersion: v1
kind: Service
metadata:
  name: simple-ray-head
  namespace: ray-cluster
spec:
  type: NodePort
  selector:
    ray.io/cluster: simple-ray-cluster
    ray.io/node-type: head
  ports:
  - name: dashboard
    port: 8265
    targetPort: 8265
    nodePort: 30266
  - name: client
    port: 10001
    targetPort: 10001
    nodePort: 30002
EOF

echo ""
echo "⏳ Waiting for Ray cluster to be ready..."
kubectl wait --for=condition=ready pod -n ray-cluster -l ray.io/cluster=simple-ray-cluster --timeout=120s || true

echo ""
echo "📊 Ray cluster status:"
kubectl get raycluster -n ray-cluster
kubectl get pods -n ray-cluster -l ray.io/cluster=simple-ray-cluster

echo ""
echo "✅ Simple Ray cluster deployed!"
echo "📈 Dashboard: http://${LINUX_HOST}:30266"
