#!/bin/bash
# Discover and test all monitoring service links dynamically

export KUBECONFIG=~/.kube/k3s-workstation-config

echo "========================================="
echo "Monitoring Service Discovery"
echo "========================================="
echo ""

# Function to test URL accessibility
test_url() {
    local url=$1
    local service=$2
    local timeout=5
    
    HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" --connect-timeout $timeout --max-time $timeout "$url" 2>/dev/null)
    
    if [[ "$HTTP_CODE" =~ ^[23][0-9][0-9]$ ]]; then
        echo "✅ $service: $url (HTTP $HTTP_CODE)"
        return 0
    else
        echo "❌ $service: $url (HTTP $HTTP_CODE or timeout)"
        return 1
    fi
}

# Get node IP
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')
echo "🔍 Node IP: $NODE_IP"
echo ""

# Discover all NodePort services
echo "🔍 Discovering NodePort services..."
ALL_SERVICES=$(kubectl get svc --all-namespaces -o json | jq -r '.items[] | select(.spec.type == "NodePort") | "\(.metadata.namespace)|\(.metadata.name)|\(.spec.ports[0].nodePort)|\(.spec.ports[0].port)"')

echo ""
echo "📊 Testing Monitoring Services:"
echo "--------------------------------"

# Test each service
declare -A WORKING_LINKS

while IFS='|' read -r namespace service nodeport port; do
    if [[ -n "$service" && "$nodeport" != "null" ]]; then
        url="http://$NODE_IP:$nodeport"
        
        # Determine service type
        case $service in
            *grafana*)
                SERVICE_TYPE="Grafana"
                ;;
            *prometheus*)
                SERVICE_TYPE="Prometheus"
                ;;
            *mlflow*)
                SERVICE_TYPE="MLflow"
                ;;
            *ray*head*|*ray*service*)
                SERVICE_TYPE="Ray Dashboard"
                ;;
            *aim*)
                SERVICE_TYPE="Aim Tracking"
                ;;
            *)
                SERVICE_TYPE="$service"
                ;;
        esac
        
        if test_url "$url" "$SERVICE_TYPE"; then
            WORKING_LINKS["$SERVICE_TYPE"]="$url"
        fi
    fi
done <<< "$ALL_SERVICES"

echo ""
echo "🔍 Testing additional Ray services..."

# Check Ray clusters and their services
RAY_CLUSTERS=$(kubectl get raycluster --all-namespaces -o json | jq -r '.items[] | "\(.metadata.namespace)|\(.metadata.name)"')

while IFS='|' read -r namespace cluster_name; do
    if [[ -n "$cluster_name" ]]; then
        echo "Ray Cluster: $cluster_name in $namespace"
        
        # Check for Ray head service
        RAY_HEAD_SVC=$(kubectl get svc -n "$namespace" -l "ray.io/cluster=$cluster_name,ray.io/node-type=head" -o json | jq -r '.items[0].metadata.name // empty')
        
        if [[ -n "$RAY_HEAD_SVC" && "$RAY_HEAD_SVC" != "null" ]]; then
            RAY_PORTS=$(kubectl get svc -n "$namespace" "$RAY_HEAD_SVC" -o json | jq -r '.spec.ports[] | select(.name == "dashboard") | .nodePort // empty')
            
            if [[ -n "$RAY_PORTS" && "$RAY_PORTS" != "null" ]]; then
                ray_url="http://$NODE_IP:$RAY_PORTS"
                if test_url "$ray_url" "Ray Dashboard ($cluster_name)"; then
                    WORKING_LINKS["Ray Dashboard"]="$ray_url"
                fi
            fi
        fi
    fi
done <<< "$RAY_CLUSTERS"

echo ""
echo "🔍 Testing Ingress services..."

# Check for Ingress services
INGRESSES=$(kubectl get ingress --all-namespaces -o json | jq -r '.items[] | "\(.metadata.namespace)|\(.metadata.name)|\(.spec.rules[0].host // "unknown")"')

while IFS='|' read -r namespace ingress_name host; do
    if [[ -n "$ingress_name" && "$host" != "unknown" && "$host" != "null" ]]; then
        ingress_url="http://$host"
        SERVICE_TYPE="$ingress_name (Ingress)"
        
        if test_url "$ingress_url" "$SERVICE_TYPE"; then
            WORKING_LINKS["$SERVICE_TYPE"]="$ingress_url"
        fi
    fi
done <<< "$INGRESSES"

echo ""
echo "========================================="
echo "✅ WORKING MONITORING LINKS"
echo "========================================="

if [ ${#WORKING_LINKS[@]} -eq 0 ]; then
    echo "❌ No working monitoring links found!"
    echo ""
    echo "🔧 Troubleshooting steps:"
    echo "1. Check if services are running: kubectl get svc --all-namespaces"
    echo "2. Check pod status: kubectl get pods --all-namespaces"
    echo "3. Check node IP: kubectl get nodes -o wide"
    echo "4. Test port connectivity: nc -zv $NODE_IP <port>"
else
    for service in "${!WORKING_LINKS[@]}"; do
        echo "📊 $service: ${WORKING_LINKS[$service]}"
    done
fi

echo ""
echo "========================================="
echo "🔧 Service Status Summary"
echo "========================================="

# Show service status
echo "Ray Clusters:"
kubectl get raycluster --all-namespaces 2>/dev/null || echo "No Ray clusters found"

echo ""
echo "Key Pods:"
kubectl get pods --all-namespaces | grep -E "(grafana|prometheus|mlflow|ray)" | head -10

echo ""
echo "NodePort Services:"
kubectl get svc --all-namespaces | grep NodePort | head -10

echo ""
echo "========================================="
echo "📝 Export Working Links"
echo "========================================="

# Create a links file for easy access
LINKS_FILE="/tmp/monitoring-links.txt"
echo "# Working Monitoring Links - Generated $(date)" > "$LINKS_FILE"
echo "# Node IP: $NODE_IP" >> "$LINKS_FILE"
echo "" >> "$LINKS_FILE"

for service in "${!WORKING_LINKS[@]}"; do
    echo "$service: ${WORKING_LINKS[$service]}" >> "$LINKS_FILE"
done

echo "📄 Links saved to: $LINKS_FILE"
echo ""
echo "🔄 To run this script again: ./scripts/discover-monitoring-links.sh"
echo "🔄 To monitor training: ./scripts/monitor-training.sh"