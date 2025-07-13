#!/usr/bin/env bash
# Deploy a working Ray cluster with proper registry config

set -e

# Load cluster configuration
source "$(dirname "$0")/../.env.cluster"

echo "🚀 Deploying Working Ray Cluster"
echo "==============================="
echo ""

# Set kubeconfig
export KUBECONFIG=~/.kube/microk8s-config

# Deploy working Ray cluster with imagePullPolicy
kubectl apply -f - <<EOF
apiVersion: ray.io/v1
kind: RayCluster
metadata:
  name: working-ray-cluster
  namespace: ray-cluster
spec:
  rayVersion: '2.47.1'
  headGroupSpec:
    rayStartParams:
      dashboard-host: '0.0.0.0'
      block: 'true'
    template:
      spec:
        containers:
        - name: ray-head
          image: rayproject/ray:2.47.1-py311
          imagePullPolicy: Always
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
          command: ["ray", "start", "--head", "--dashboard-host=0.0.0.0", "--block"]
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
          image: rayproject/ray:2.47.1-py311
          imagePullPolicy: Always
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
---
apiVersion: v1
kind: Service
metadata:
  name: working-ray-head
  namespace: ray-cluster
spec:
  type: NodePort
  selector:
    ray.io/cluster: working-ray-cluster
    ray.io/node-type: head
  ports:
  - name: dashboard
    port: 8265
    targetPort: 8265
    nodePort: 30267
  - name: client
    port: 10001
    targetPort: 10001
    nodePort: 30003
EOF

echo ""
echo "⏳ Waiting for Ray cluster to be ready..."
sleep 10

echo ""
echo "📊 Ray cluster status:"
kubectl get raycluster -n ray-cluster working-ray-cluster
kubectl get pods -n ray-cluster -l ray.io/cluster=working-ray-cluster

echo ""
echo "⏳ Waiting for pods to be ready..."
kubectl wait --for=condition=ready pod -n ray-cluster -l ray.io/cluster=working-ray-cluster --timeout=180s || echo "Some pods may still be starting..."

echo ""
echo "✅ Working Ray cluster deployed!"
echo "📈 Dashboard: http://${LINUX_HOST}:30267"
echo ""
echo "🧪 Testing Ray connection..."
kubectl exec -n ray-cluster \$(kubectl get pods -n ray-cluster -l ray.io/node-type=head,ray.io/cluster=working-ray-cluster -o jsonpath='{.items[0].metadata.name}') -- python -c "
import ray
ray.init()
print('Ray cluster info:', ray.cluster_resources())
ray.shutdown()
print('✅ Ray connection successful!')
" || echo "❌ Ray connection test failed"
