#!/bin/bash
# Generate current working monitoring links

export KUBECONFIG=~/.kube/k3s-workstation-config

# Function to test URL accessibility
test_url() {
    local url=$1
    local timeout=3
    HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" --connect-timeout $timeout --max-time $timeout "$url" 2>/dev/null)
    [[ "$HTTP_CODE" =~ ^[23][0-9][0-9]$ ]]
}

# Get node IP
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

echo "========================================="
echo "🔗 Current Working Monitoring Links"
echo "========================================="
echo ""

FOUND_LINKS=""

# Check Grafana
GRAFANA_PORT=$(kubectl get svc grafana -n monitoring -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null)
if [[ -n "$GRAFANA_PORT" && "$GRAFANA_PORT" != "null" ]]; then
    GRAFANA_URL="http://$NODE_IP:$GRAFANA_PORT"
    if test_url "$GRAFANA_URL"; then
        echo "📊 Grafana: $GRAFANA_URL"
        echo "   Username: admin"
        echo "   Password: admin_secret"
        echo ""
        FOUND_LINKS="yes"
    fi
fi

# Check Prometheus
PROM_PORT=$(kubectl get svc prometheus -n monitoring -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null)
if [[ -n "$PROM_PORT" && "$PROM_PORT" != "null" ]]; then
    PROM_URL="http://$NODE_IP:$PROM_PORT"
    if test_url "$PROM_URL"; then
        echo "📈 Prometheus: $PROM_URL"
        echo "   Direct access to metrics and targets"
        echo ""
        FOUND_LINKS="yes"
    fi
fi

# Check MLflow
MLFLOW_PORT=$(kubectl get svc mlflow-server -n mlflow -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null)
if [[ -n "$MLFLOW_PORT" && "$MLFLOW_PORT" != "null" ]]; then
    MLFLOW_URL="http://$NODE_IP:$MLFLOW_PORT"
    if test_url "$MLFLOW_URL"; then
        echo "🧪 MLflow: $MLFLOW_URL"
        echo "   Training experiments and metrics"
        echo ""
        FOUND_LINKS="yes"
    fi
fi

# Check Ray Dashboard
RAY_CLUSTER=$(kubectl get raycluster -n ray-cluster -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
if [[ -n "$RAY_CLUSTER" && "$RAY_CLUSTER" != "null" ]]; then
    # Try to find Ray service with NodePort
    RAY_SERVICES=$(kubectl get svc -n ray-cluster --no-headers | grep NodePort | head -5)
    while IFS= read -r line; do
        if [[ "$line" == *"ray"* ]]; then
            RAY_SVC_NAME=$(echo "$line" | awk '{print $1}')
            RAY_PORT=$(echo "$line" | grep -o '[0-9]\+:[0-9]\+' | grep ':31' | head -1 | cut -d':' -f2)
            if [[ -n "$RAY_PORT" ]]; then
                RAY_URL="http://$NODE_IP:$RAY_PORT"
                if test_url "$RAY_URL"; then
                    echo "⚡ Ray Dashboard: $RAY_URL"
                    echo "   Cluster: $RAY_CLUSTER"
                    echo "   Service: $RAY_SVC_NAME"
                    echo ""
                    FOUND_LINKS="yes"
                    break
                fi
            fi
        fi
    done <<< "$RAY_SERVICES"
fi

# Check Aim
AIM_PORT=$(kubectl get svc aim-server -n aim-tracking -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null)
if [[ -n "$AIM_PORT" && "$AIM_PORT" != "null" ]]; then
    AIM_URL="http://$NODE_IP:$AIM_PORT"
    if test_url "$AIM_URL"; then
        echo "🎯 Aim Tracking: $AIM_URL"
        echo "   Experiment tracking and visualization"
        echo ""
        FOUND_LINKS="yes"
    fi
fi

# If no links found, show debug info
if [[ -z "$FOUND_LINKS" ]]; then
    echo "❌ No working monitoring links found!"
    echo "Node IP: $NODE_IP"
    echo ""
    echo "Troubleshooting:"
    echo "1. Check service status:"
    echo "   kubectl get svc --all-namespaces | grep NodePort"
    echo ""
    echo "2. Check pod status:"
    echo "   kubectl get pods -n monitoring"
    echo "   kubectl get pods -n ray-cluster"
    echo ""
    echo "3. Check Ray cluster:"
    echo "   kubectl get raycluster -n ray-cluster"
    echo ""
else
    echo "========================================="
    echo "💡 Quick Access:"
    echo "   - Monitor training: ./scripts/monitor-training.sh"
    echo "   - Check logs: kubectl logs -n ray-cluster -f \$(kubectl get pods -n ray-cluster -l job-name=smollm3-stage1-multi-gpu-efficient -o jsonpath='{.items[0].metadata.name}')"
    echo "   - GPU status: kubectl exec -n ray-cluster \$(kubectl get pods -n ray-cluster -l ray.io/node-type=worker -o jsonpath='{.items[0].metadata.name}') -- nvidia-smi"
    echo "========================================="
fi
