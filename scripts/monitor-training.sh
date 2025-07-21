#!/bin/bash
# Monitor multi-GPU training progress

export KUBECONFIG=~/.kube/k3s-workstation-config

# Ensure bash is being used
if [ -z "$BASH_VERSION" ]; then
    exec bash "$0" "$@"
fi

echo "========================================="
echo "Multi-GPU Training Monitor"
echo "========================================="
echo ""

# Check Ray cluster status
echo "🔷 Ray Cluster Status:"
kubectl get raycluster -n ray-cluster
kubectl get pods -n ray-cluster -l ray.io/cluster=sedd-ray-efficient
echo ""

# Check training job status
echo "🔷 Training Job Status:"
kubectl get jobs -n ray-cluster -l app=smollm3-training
kubectl get pods -n ray-cluster -l job-name=smollm3-stage1-multi-gpu-efficient
echo ""

# Check GPU utilization
echo "🔷 GPU Utilization:"
echo "Worker 1:"
kubectl exec -n ray-cluster $(kubectl get pods -n ray-cluster -l ray.io/node-type=worker,ray.io/cluster=sedd-ray-efficient -o jsonpath='{.items[0].metadata.name}' 2>/dev/null) -- nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || echo "Worker 1 not available"

echo "Worker 2:"
kubectl exec -n ray-cluster $(kubectl get pods -n ray-cluster -l ray.io/node-type=worker,ray.io/cluster=sedd-ray-efficient -o jsonpath='{.items[1].metadata.name}' 2>/dev/null) -- nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || echo "Worker 2 not available"
echo ""

# Get recent training logs
echo "🔷 Recent Training Logs:"
POD_NAME=$(kubectl get pods -n ray-cluster -l job-name=smollm3-stage1-multi-gpu-efficient -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
if [ ! -z "$POD_NAME" ]; then
    echo "Pod: $POD_NAME"
    kubectl logs -n ray-cluster $POD_NAME --tail=30
else
    echo "No training pod found"
fi
echo ""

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
echo "📊 Discovering Dashboard Links:"
echo "========================================="

# Test and display working links
FOUND_LINKS=""

# Check Grafana
GRAFANA_PORT=$(kubectl get svc grafana -n monitoring -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null)
if [[ -n "$GRAFANA_PORT" && "$GRAFANA_PORT" != "null" ]]; then
    GRAFANA_URL="http://$NODE_IP:$GRAFANA_PORT"
    if test_url "$GRAFANA_URL"; then
        echo "✅ Grafana: $GRAFANA_URL"
        FOUND_LINKS="yes"
    else
        echo "❌ Grafana: $GRAFANA_URL (not responding)"
    fi
fi

# Check Prometheus
PROM_PORT=$(kubectl get svc prometheus -n monitoring -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null)
if [[ -n "$PROM_PORT" && "$PROM_PORT" != "null" ]]; then
    PROM_URL="http://$NODE_IP:$PROM_PORT"
    if test_url "$PROM_URL"; then
        echo "✅ Prometheus: $PROM_URL"
        FOUND_LINKS="yes"
    else
        echo "❌ Prometheus: $PROM_URL (not responding)"
    fi
fi

# Check MLflow
MLFLOW_PORT=$(kubectl get svc mlflow-server -n mlflow -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null)
if [[ -n "$MLFLOW_PORT" && "$MLFLOW_PORT" != "null" ]]; then
    MLFLOW_URL="http://$NODE_IP:$MLFLOW_PORT"
    if test_url "$MLFLOW_URL"; then
        echo "✅ MLflow: $MLFLOW_URL"
        FOUND_LINKS="yes"
    else
        echo "❌ MLflow: $MLFLOW_URL (not responding)"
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
                    echo "✅ Ray Dashboard: $RAY_URL"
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
        echo "✅ Aim Tracking: $AIM_URL"
        FOUND_LINKS="yes"
    else
        echo "❌ Aim Tracking: $AIM_URL (not responding)"
    fi
fi

# If no links found, show debug info
if [[ -z "$FOUND_LINKS" ]]; then
    echo "❌ No working monitoring links found!"
    echo "Node IP: $NODE_IP"
    echo ""
    echo "Available NodePort services:"
    kubectl get svc --all-namespaces | grep NodePort
fi

echo "========================================="
