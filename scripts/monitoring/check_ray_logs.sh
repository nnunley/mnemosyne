#!/usr/bin/env bash
# Check Ray logs and status

export KUBECONFIG=~/.kube/microk8s-config

echo "📜 Ray Cluster Logs"
echo "=================="
echo ""

# Check if Ray head is running
RAY_HEAD_POD=$(kubectl get pods -n ray-cluster -l app=ray-head -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)

if [ -z "$RAY_HEAD_POD" ]; then
    echo "❌ No Ray head pod found"
else
    echo "Ray Head Pod: $RAY_HEAD_POD"
    echo ""

    # Check pod status
    kubectl describe pod -n ray-cluster $RAY_HEAD_POD | grep -A 5 "Status:"
    echo ""

    # Get logs if running
    if kubectl get pod -n ray-cluster $RAY_HEAD_POD | grep -q Running; then
        echo "📋 Ray Head Logs (last 20 lines):"
        kubectl logs -n ray-cluster $RAY_HEAD_POD --tail=20
        echo ""

        # Check Ray status from inside pod
        echo "🔍 Ray Cluster Status:"
        kubectl exec -n ray-cluster $RAY_HEAD_POD -- ray status 2>/dev/null || echo "Cannot get Ray status"
    else
        echo "⏳ Pod not running yet. Current events:"
        kubectl describe pod -n ray-cluster $RAY_HEAD_POD | grep -A 20 "Events:" | tail -20
    fi
fi

echo ""
echo "🎮 GPU Worker Status:"
RAY_WORKER_POD=$(kubectl get pods -n ray-cluster -l app=ray-worker-gpu -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)

if [ -n "$RAY_WORKER_POD" ]; then
    kubectl get pod -n ray-cluster $RAY_WORKER_POD
    if kubectl get pod -n ray-cluster $RAY_WORKER_POD | grep -q Running; then
        echo "GPU allocation:"
        kubectl describe pod -n ray-cluster $RAY_WORKER_POD | grep -A 5 "nvidia.com/gpu:"
    fi
fi
