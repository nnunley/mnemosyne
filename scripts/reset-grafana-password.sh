#!/bin/bash
# Reset Grafana admin password

echo "🔐 Resetting Grafana admin password..."

# Check which namespace has Grafana
NAMESPACE=$(kubectl get deployment --all-namespaces | grep grafana | head -1 | awk '{print $1}')

if [ -z "$NAMESPACE" ]; then
    echo "❌ Grafana deployment not found"
    exit 1
fi

echo "Found Grafana in namespace: $NAMESPACE"

# Get the pod name
POD=$(kubectl get pods -n $NAMESPACE -l app=grafana -o jsonpath='{.items[0].metadata.name}')

if [ -z "$POD" ]; then
    echo "❌ Grafana pod not found"
    exit 1
fi

echo "Grafana pod: $POD"

# Reset password to 'admin'
echo "Resetting password to 'admin'..."
kubectl exec -n $NAMESPACE $POD -- grafana-cli admin reset-admin-password admin

echo "✅ Password reset complete!"
echo ""
echo "📊 Grafana Login:"
echo "  URL: http://<gpu-host>:30301"
echo "  Username: admin"
echo "  Password: admin"
echo ""
echo "⚠️  Please change the password after logging in!"
