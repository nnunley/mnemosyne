#!/bin/bash
# Verify Ray metrics are being exported and scraped by Prometheus

export KUBECONFIG=~/.kube/k3s-workstation-config

echo "========================================="
echo "Ray Metrics Verification"
echo "========================================="
echo ""

# Check if Ray cluster is running
echo "🔍 Checking Ray cluster status..."
RAY_CLUSTER=$(kubectl get raycluster -n ray-cluster -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
if [ -z "$RAY_CLUSTER" ]; then
    echo "❌ No Ray cluster found!"
    exit 1
fi
echo "✅ Found Ray cluster: $RAY_CLUSTER"
echo ""

# Check Ray head pod
echo "🔍 Checking Ray head pod..."
RAY_HEAD_POD=$(kubectl get pods -n ray-cluster -l ray.io/node-type=head,ray.io/cluster=$RAY_CLUSTER -o jsonpath='{.items[0].metadata.name}')
if [ -z "$RAY_HEAD_POD" ]; then
    echo "❌ No Ray head pod found!"
    exit 1
fi
echo "✅ Ray head pod: $RAY_HEAD_POD"
echo ""

# Check if metrics are exposed
echo "🔍 Checking Ray metrics endpoint..."
METRICS_CHECK=$(kubectl exec -n ray-cluster $RAY_HEAD_POD -- curl -s http://localhost:8080/metrics | head -10)
if [[ $METRICS_CHECK == *"ray_"* ]]; then
    echo "✅ Ray metrics are being exposed!"
    echo "Sample metrics:"
    kubectl exec -n ray-cluster $RAY_HEAD_POD -- curl -s http://localhost:8080/metrics | grep -E "^ray_" | head -5
else
    echo "❌ Ray metrics not found at :8080/metrics"
    echo ""
    echo "🔧 Attempting to enable metrics export..."
    
    # Check if Ray is configured with metrics
    kubectl exec -n ray-cluster $RAY_HEAD_POD -- ray status
fi
echo ""

# Check Prometheus configuration
echo "🔍 Checking Prometheus configuration..."
PROM_POD=$(kubectl get pods -n monitoring -l app.kubernetes.io/name=prometheus -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
if [ -z "$PROM_POD" ]; then
    echo "❌ Prometheus not found in monitoring namespace!"
    echo "Try checking other namespaces:"
    kubectl get pods --all-namespaces | grep prometheus
else
    echo "✅ Prometheus pod: $PROM_POD"
    
    # Check if Ray job is in Prometheus targets
    echo ""
    echo "🔍 Checking Prometheus targets for Ray..."
    kubectl exec -n monitoring $PROM_POD -c prometheus -- wget -qO- http://localhost:9090/api/v1/targets | grep -o "ray-cluster" | head -1 && echo "✅ Ray cluster found in Prometheus targets" || echo "⚠️  Ray cluster not found in Prometheus targets"
fi
echo ""

# Check service discovery
echo "🔍 Checking Ray services..."
kubectl get svc -n ray-cluster -l ray.io/cluster=$RAY_CLUSTER
echo ""

# Create a ServiceMonitor if it doesn't exist
echo "🔧 Ensuring ServiceMonitor exists for Ray metrics..."
cat > /tmp/ray-servicemonitor.yaml << EOF
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: ray-cluster-metrics
  namespace: monitoring
  labels:
    app: ray
    prometheus: kube-prometheus
spec:
  selector:
    matchLabels:
      ray.io/cluster: $RAY_CLUSTER
  namespaceSelector:
    matchNames:
    - ray-cluster
  endpoints:
  - port: metrics
    interval: 15s
    path: /metrics
EOF

# Check if ServiceMonitor CRD exists
if kubectl get crd servicemonitors.monitoring.coreos.com &>/dev/null; then
    echo "✅ ServiceMonitor CRD found, applying configuration..."
    kubectl apply -f /tmp/ray-servicemonitor.yaml
else
    echo "⚠️  ServiceMonitor CRD not found. Using direct Prometheus config instead..."
    
    # Create a simple service for metrics if needed
    cat > /tmp/ray-metrics-service.yaml << EOF
apiVersion: v1
kind: Service
metadata:
  name: ray-metrics-service
  namespace: ray-cluster
  labels:
    app: ray-metrics
spec:
  selector:
    ray.io/node-type: head
    ray.io/cluster: $RAY_CLUSTER
  ports:
  - name: metrics
    port: 8080
    targetPort: 8080
EOF
    
    kubectl apply -f /tmp/ray-metrics-service.yaml
    echo "✅ Created metrics service"
fi

# Clean up
rm -f /tmp/ray-servicemonitor.yaml /tmp/ray-metrics-service.yaml

echo ""
echo "========================================="
echo "📊 Testing Metrics Query"
echo "========================================="
echo ""

# Test a simple metrics query via Ray dashboard
RAY_DASHBOARD="http://<gpu-host>:31266"
echo "🔍 Testing Ray dashboard metrics endpoint..."
curl -s "$RAY_DASHBOARD/api/metrics" | jq '.data' | head -20 || echo "⚠️  Could not fetch metrics from Ray dashboard"

echo ""
echo "========================================="
echo "✅ Verification Complete!"
echo "========================================="
echo ""
echo "Next steps:"
echo "1. If metrics are missing, restart Ray cluster with:"
echo "   kubectl delete raycluster $RAY_CLUSTER -n ray-cluster"
echo "   kubectl apply -f k8s/raycluster-scaled.yaml"
echo ""
echo "2. Wait 2-3 minutes for metrics to start flowing"
echo ""
echo "3. Check Grafana dashboards at:"
echo "   http://<gpu-host>:30301"
echo ""