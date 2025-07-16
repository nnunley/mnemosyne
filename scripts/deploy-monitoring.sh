#!/bin/bash
set -e

# Deploy unified monitoring stack
# Single pane of glass: Grafana with all metrics

echo "🎯 Deploying Unified Monitoring Stack"
echo "===================================="

# Set Kubernetes context
export KUBECONFIG=~/.kube/k3s-workstation-config

# Deploy monitoring stack
kubectl apply -f k8s/monitoring-stack.yaml

echo "✅ Monitoring stack deployed"
echo ""
echo "📊 Access points:"
echo "  - Grafana: http://<gpu-host>:30301"
echo "  - All metrics flow to single dashboard"
echo ""
echo "Note: MLflow, Aim, and Ray metrics are integrated into Grafana"
