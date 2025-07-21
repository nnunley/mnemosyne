#!/bin/bash
# Check the status of multi-GPU training

export KUBECONFIG=~/.kube/k3s-workstation-config

echo "========================================"
echo "Multi-GPU Training Status Check"
echo "========================================"
echo ""

# Check Ray cluster
echo "🔷 Ray Cluster Status:"
kubectl get raycluster -n ray-cluster
echo ""

# Check Ray pods
echo "🔷 Ray Pods:"
kubectl get pods -n ray-cluster -l ray.io/cluster=sedd-ray-training-scaled
echo ""

# Check training job
echo "🔷 Training Job:"
kubectl get jobs -n ray-cluster -l app=smollm3-training
echo ""

# Check training pod
echo "🔷 Training Pod:"
kubectl get pods -n ray-cluster -l job-name=smollm3-stage1-multi-gpu
echo ""

# Check GPU usage
echo "🔷 GPU Usage:"
echo "Worker 1:"
kubectl exec -n ray-cluster $(kubectl get pods -n ray-cluster -l ray.io/node-type=worker,ray.io/cluster=sedd-ray-training-scaled -o jsonpath='{.items[0].metadata.name}' 2>/dev/null) -- nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || echo "Worker 1 not available"
echo ""
echo "Worker 2:"
kubectl exec -n ray-cluster $(kubectl get pods -n ray-cluster -l ray.io/node-type=worker,ray.io/cluster=sedd-ray-training-scaled -o jsonpath='{.items[1].metadata.name}' 2>/dev/null) -- nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || echo "Worker 2 not available"
echo ""

# Get latest logs
echo "🔷 Latest Training Logs (last 20 lines):"
POD_NAME=$(kubectl get pods -n ray-cluster -l job-name=smollm3-stage1-multi-gpu -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
if [ ! -z "$POD_NAME" ]; then
    kubectl logs -n ray-cluster $POD_NAME --tail=20
else
    echo "No training pod found"
fi
echo ""

echo "========================================"
echo "📊 Dashboards:"
echo "Ray: http://<gpu-host>:31266"
echo "MLflow: http://<gpu-host>:30500"
echo "Grafana: http://<gpu-host>:30301"
echo "========================================"
