#!/usr/bin/env bash
# Monitor Ray cluster training with metrics

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"
export KUBECONFIG

echo "🔍 Monitoring Ray Cluster Training with Metrics"
echo "=============================================="
echo ""

# Function to check pod status
check_pods() {
    echo "📊 Pod Status:"
    kubectl get pods -n ray-cluster -o wide
    echo ""
}

# Function to check Ray cluster status
check_ray_status() {
    echo "🌟 Ray Cluster Status:"
    RAY_HEAD_POD=$(kubectl get pods -n ray-cluster -l app=ray-head -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)

    if [[ -n "$RAY_HEAD_POD" ]]; then
        kubectl exec -n ray-cluster $RAY_HEAD_POD -- python -c "import ray; print('Ray installed')" 2>/dev/null || echo "Ray not yet installed"
    else
        echo "Ray head pod not ready"
    fi
    echo ""
}

# Function to show training logs
show_training_logs() {
    echo "📝 Training Logs (last 20 lines):"
    kubectl logs -n ray-cluster job/sedd-training-with-metrics --tail=20 2>/dev/null || echo "Training job not started yet"
    echo ""
}

# Function to check metrics in Redis
check_redis_metrics() {
    echo "📈 Redis Metrics:"
    # This would require redis-cli installed locally
    echo "To view metrics, connect to Redis at: <nas-host>:6379"
    echo ""
}

# Function to show Ray dashboard info
show_dashboard_info() {
    echo "🎯 Ray Dashboard: ${RAY_DASHBOARD_URL}"
    echo "📊 Check the dashboard for:"
    echo "  - Cluster resources and utilization"
    echo "  - Running jobs and tasks"
    echo "  - GPU allocation and usage"
    echo ""
}

# Main monitoring loop
while true; do
    clear
    echo "🔍 Ray Cluster Training Monitor - $(date)"
    echo "=========================================="
    echo ""

    check_pods
    check_ray_status
    show_training_logs
    show_dashboard_info

    echo "🔄 Refreshing in 10 seconds... (Ctrl+C to exit)"
    sleep 10
done
