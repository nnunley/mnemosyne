#!/usr/bin/env bash
# Check if MicroK8s GPU operator is ready

echo "🔍 Checking MicroK8s GPU Readiness"
echo "=================================="
echo ""

# Check GPU operator pods
echo "GPU Operator Pods Status:"
ssh <user>@<gpu-host> "microk8s kubectl get pods -n gpu-operator-resources"

echo ""
echo "Node GPU Resources:"
ssh <user>@<gpu-host> "microk8s kubectl describe node ndn | grep -A 5 'nvidia.com/gpu:' || echo 'GPU resources not yet visible'"

echo ""
echo "Available GPU Resources:"
ssh <user>@<gpu-host> "microk8s kubectl get nodes -o json | jq '.items[0].status.allocatable' | grep nvidia || echo 'GPUs not yet schedulable'"

echo ""
echo "Physical GPU Status:"
ssh <user>@<gpu-host> "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv"

echo ""
# Check if GPUs are ready
if ssh <user>@<gpu-host> "microk8s kubectl get nodes -o json | jq '.items[0].status.allocatable' | grep -q nvidia"; then
    echo "✅ GPUs are ready for Kubernetes workloads!"
    echo ""
    echo "Next: Run ./setup_hybrid_cluster.sh"
else
    echo "⏳ GPU operator still initializing..."
    echo "This can take 5-10 minutes on first install."
    echo "Run this script again in a few minutes."
fi
