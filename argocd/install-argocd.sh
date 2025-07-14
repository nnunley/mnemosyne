#!/bin/bash
set -e

echo "🚀 Installing ArgoCD on k3s cluster"
echo "=================================="

export KUBECONFIG=~/.kube/k3s-workstation-config

# Create ArgoCD namespace
echo "📁 Creating argocd namespace..."
kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -

# Install ArgoCD
echo "📦 Installing ArgoCD..."
kubectl apply -n argocd -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml

# Wait for ArgoCD to be ready
echo "⏳ Waiting for ArgoCD to be ready..."
kubectl wait --for=condition=available --timeout=300s deployment/argocd-server -n argocd

# Create NodePort service for external access
echo "🌐 Creating external access service..."
kubectl apply -f - <<EOF
apiVersion: v1
kind: Service
metadata:
  name: argocd-server-nodeport
  namespace: argocd
spec:
  type: NodePort
  ports:
  - name: server
    port: 80
    targetPort: 8080
    nodePort: 30080
  selector:
    app.kubernetes.io/name: argocd-server
EOF

# Get initial admin password
echo "🔑 Getting ArgoCD admin password..."
ADMIN_PASSWORD=$(kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath="{.data.password}" | base64 -d)

# Get external IP
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

echo ""
echo "✅ ArgoCD Installation Complete!"
echo ""
echo "🎯 Access Information:"
echo "  URL: http://$NODE_IP:30080"
echo "  Username: admin"
echo "  Password: $ADMIN_PASSWORD"
echo ""
echo "📝 Next steps:"
echo "1. Access ArgoCD UI at the URL above"
echo "2. Change the admin password"
echo "3. Create applications for your deployments"
echo ""

# Save access info
cat > argocd-access.txt <<EOF
ArgoCD Access Information
========================
URL: http://$NODE_IP:30080
Username: admin
Password: $ADMIN_PASSWORD

Generated: $(date)
EOF

echo "💾 Access info saved to argocd-access.txt"
