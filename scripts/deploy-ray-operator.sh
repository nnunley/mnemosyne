#!/bin/bash
set -e

# Deploy KubeRay Operator separately
echo "🚀 Deploying KubeRay Operator"
echo "=================================="

# Set Kubernetes context
export KUBECONFIG=~/.kube/k3s-workstation-config

# Check if operator already exists
if kubectl get deployment -n kuberay-system kuberay-operator >/dev/null 2>&1; then
    echo "✅ KubeRay operator already deployed"
else
    echo "📦 Installing KubeRay operator..."
    # Use the official KubeRay operator with Kustomize
    kubectl create -k "github.com/ray-project/kuberay/ray-operator/config/default?ref=v1.1.0&timeout=90s"

    echo "⏳ Waiting for operator to be ready..."
    kubectl wait --namespace=kuberay-system \
        --for=condition=available \
        --timeout=300s \
        deployment/kuberay-operator
fi

echo "📊 KubeRay Operator Status:"
kubectl get pods -n kuberay-system

echo "✅ KubeRay operator is ready!"
