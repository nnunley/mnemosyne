#!/bin/bash
set -e

echo "🔄 Setting up ArgoCD + Gitea Integration"
echo "======================================"

export KUBECONFIG=~/.kube/k3s-workstation-config

# Wait for ArgoCD to be ready
echo "⏳ Waiting for ArgoCD to be ready..."
kubectl wait --for=condition=available --timeout=600s deployment/argocd-server -n argocd

# Create NodePort service for ArgoCD
echo "🌐 Creating ArgoCD external access..."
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

# Apply Gitea integration configuration
echo "🔧 Configuring Gitea integration..."
kubectl apply -f argocd/gitea-integration.yaml

# Restart ArgoCD server to pick up new config
echo "🔄 Restarting ArgoCD server..."
kubectl rollout restart deployment/argocd-server -n argocd
kubectl wait --for=condition=available --timeout=300s deployment/argocd-server -n argocd

# Get ArgoCD admin password
echo "🔑 Getting ArgoCD credentials..."
ADMIN_PASSWORD=$(kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath="{.data.password}" | base64 -d 2>/dev/null || echo "admin")

# Get node IP
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

# Get Gitea URL
GITEA_IP=$(kubectl get service gitea-external -n gitea -o jsonpath='{.spec.clusterIP}' 2>/dev/null || echo "gitea.gitea.svc.cluster.local")
GITEA_PORT=$(kubectl get service gitea-external -n gitea -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null || echo "30300")

echo ""
echo "✅ ArgoCD + Gitea Integration Complete!"
echo ""
echo "🎯 Access Information:"
echo "  ArgoCD UI: http://$NODE_IP:30080"
echo "  Username: admin"
echo "  Password: $ADMIN_PASSWORD"
echo ""
echo "  Gitea UI: http://$NODE_IP:$GITEA_PORT"
echo ""
echo "📝 Next Steps:"
echo "1. Access ArgoCD at http://$NODE_IP:30080"
echo "2. Verify the 'ray-cluster' application is syncing"
echo "3. Set up Gitea webhook (see webhook-setup.md)"
echo "4. Commit changes to trigger ArgoCD sync"
echo ""

# Create webhook setup instructions
cat > argocd/webhook-setup.md <<EOF
# Gitea Webhook Setup for ArgoCD

## 1. Access Gitea
- URL: http://$NODE_IP:$GITEA_PORT
- Login with your Gitea credentials

## 2. Navigate to Repository Settings
- Go to your \`diffusion_model\` repository
- Click on "Settings" → "Webhooks"

## 3. Add ArgoCD Webhook
- Click "Add Webhook" → "Gitea"
- **Payload URL**: \`http://argocd-server.argocd.svc.cluster.local:80/api/webhook\`
- **Secret**: \`diffusion-model-webhook\`
- **Trigger On**:
  - ✅ Push events
  - ✅ Pull request events
- **Active**: ✅ Checked

## 4. Test Webhook
\`\`\`bash
# Make a test commit
echo "# Test ArgoCD sync" >> README.md
git add README.md
git commit -m "test: trigger ArgoCD sync"
git push origin main
\`\`\`

## 5. Monitor in ArgoCD
- Go to ArgoCD UI: http://$NODE_IP:30080
- Watch the "ray-cluster" application sync automatically
- Check sync status and any errors

## Troubleshooting
- Check ArgoCD server logs: \`kubectl logs deployment/argocd-server -n argocd\`
- Verify webhook delivery in Gitea repository settings
- Check repository credentials in ArgoCD
EOF

echo "📚 Webhook setup guide saved to argocd/webhook-setup.md"

# Save connection details
cat > argocd/argocd-access.txt <<EOF
ArgoCD + Gitea Integration
=========================

ArgoCD Access:
- URL: http://$NODE_IP:30080
- Username: admin
- Password: $ADMIN_PASSWORD

Gitea Access:
- URL: http://$NODE_IP:$GITEA_PORT

Webhook Secret: diffusion-model-webhook

Applications Configured:
- ray-cluster: Manages Ray cluster deployment
- sedd-training: Manages training job definitions

Generated: $(date)
EOF

echo "💾 Access details saved to argocd/argocd-access.txt"
