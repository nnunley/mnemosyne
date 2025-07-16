#!/bin/bash
set -e

# Deploy K8s operators
# Handles complexity through operators instead of manual configs

echo "🤖 Deploying Kubernetes Operators"
echo "================================"

# Set Kubernetes context
export KUBECONFIG=~/.kube/k3s-workstation-config

# Deploy operators
kubectl apply -f k8s/operators.yaml

# Deploy KubeRay operator if not exists
if ! kubectl get deployment -n kuberay-system kuberay-operator 2>/dev/null; then
    echo "Installing KubeRay operator..."
    kubectl create -k "github.com/ray-project/kuberay/manifests/cluster-scope-resources?ref=v0.6.0"
    kubectl apply -k "github.com/ray-project/kuberay/manifests/base?ref=v0.6.0"
fi

echo "✅ Operators deployed"
