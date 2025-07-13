#!/usr/bin/env bash
# Install ArgoCD on MicroK8s

export KUBECONFIG=~/.kube/microk8s-config

echo "🚀 Installing ArgoCD (Open Source GitOps)"
echo "========================================"
echo ""

# Create ArgoCD namespace
kubectl create namespace argocd || echo "Namespace already exists"

# Install ArgoCD
echo "📦 Installing ArgoCD..."
kubectl apply -n argocd -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml

echo -e "\n⏳ Waiting for ArgoCD to be ready..."
kubectl wait --for=condition=available --timeout=300s deployment/argocd-server -n argocd

# Get initial admin password
echo -e "\n🔑 Getting initial admin password..."
ARGOCD_PASSWORD=$(kubectl get secret argocd-initial-admin-secret -n argocd -o jsonpath="{.data.password}" | base64 -d)

# Expose ArgoCD server
echo -e "\n🌐 Exposing ArgoCD server..."
kubectl patch svc argocd-server -n argocd -p '{"spec": {"type": "NodePort", "ports": [{"port": 80, "nodePort": 30080}]}}'

echo -e "\n✅ ArgoCD Installation Complete!"
echo ""
echo "🎯 Access ArgoCD:"
echo "• URL: http://<gpu-host>:30080"
echo "• Username: admin"
echo "• Password: $ARGOCD_PASSWORD"
echo ""
echo "💡 Next steps:"
echo "1. Login to ArgoCD UI"
echo "2. Create application for Ray cluster"
echo "3. Connect to Git repository"
echo ""
echo "🔧 CLI access:"
echo "kubectl port-forward svc/argocd-server -n argocd 8080:443"
echo "argocd login localhost:8080"
