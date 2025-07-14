# SEDD Training GitOps with ArgoCD + Gitea

## Overview

This setup provides complete GitOps deployment tracking for your SEDD training infrastructure using ArgoCD integrated with your Gitea instance. Every deployment change is tracked, versioned, and can be rolled back.

## 🚀 Quick Start

### 1. Access ArgoCD Dashboard
```bash
# ArgoCD URL: http://<gpu-host>:30080
# Username: admin
# Password: FFMCzb3j9VJYl81R
```

### 2. Deploy Ray Cluster
```bash
./argocd/deployment-ops.sh deploy-ray
```

### 3. Check Status
```bash
./argocd/deployment-ops.sh status
```

### 4. Create Deployment Snapshot
```bash
./argocd/deployment-ops.sh snapshot "before-training-run"
```

## 📋 Applications Managed

1. **ray-cluster-gpu**: Ray cluster with GPU workers
   - Path: `kustomize/base/ray-only`
   - Auto-sync: ✅ Enabled
   - Self-heal: ✅ Enabled

2. **sedd-training-jobs**: Training job definitions
   - Path: `k8s/training-jobs`
   - Auto-sync: ❌ Manual (for safety)
   - Self-heal: ❌ Manual control

3. **sedd-monitoring**: Monitoring stack
   - Path: `k8s/monitoring`
   - Auto-sync: ✅ Enabled

## 🔄 GitOps Workflow

### Making Changes
1. **Edit Configuration**: Modify YAML files in the repository
2. **Commit Changes**: Git commit with descriptive message
3. **Push to Gitea**: `git push origin main`
4. **Webhook Triggers**: Gitea webhook notifies ArgoCD
5. **Auto-Sync**: ArgoCD syncs changes automatically
6. **Monitor**: Check ArgoCD dashboard for deployment status

### Manual Operations
```bash
# Sync specific application
./argocd/deployment-ops.sh sync ray-cluster-gpu

# View deployment history
./argocd/deployment-ops.sh history ray-cluster-gpu

# Rollback to specific commit
./argocd/deployment-ops.sh rollback ray-cluster-gpu abc123def456

# Create snapshot before major change
./argocd/deployment-ops.sh snapshot "before-model-update"

# Restore from snapshot
./argocd/deployment-ops.sh restore "before-model-update"
```

## 🔧 Configuration Files

### ArgoCD Applications
- `argocd/ray-deployment-tracking.yaml` - Application definitions
- `argocd/argocd-config.yaml` - ArgoCD configuration
- `argocd/gitea-integration.yaml` - Gitea integration

### Kustomize Deployments
- `kustomize/base/ray-only/` - Ray cluster configuration
- `k8s/training-jobs/` - Training job templates
- `k8s/monitoring/` - Monitoring stack

## 📊 Monitoring & Tracking

### ArgoCD Dashboard
- **URL**: http://<gpu-host>:30080
- **Features**:
  - Real-time sync status
  - Deployment history
  - Resource visualization
  - Rollback capabilities

### Deployment Tracking
- **Git Commits**: Every change tied to specific commit
- **Snapshots**: Point-in-time deployment states
- **History**: 20 revisions kept for training jobs, 10 for infrastructure
- **Health Checks**: Continuous monitoring of application health

### Rollback Procedures
1. **Immediate Rollback**: Use ArgoCD dashboard or CLI
2. **Snapshot Restore**: Restore to known good state
3. **Git Revert**: Revert problematic commits
4. **Manual Override**: Emergency manual intervention

## 🔄 Training Deployment Flow

### 1. Development
```bash
# Make changes to training configuration
vim k8s/training-jobs/sedd-gpu-training.yaml

# Commit changes
git add .
git commit -m "feat: update GPU memory allocation for training"
git push origin main
```

### 2. Automatic Deployment
- Gitea webhook triggers ArgoCD
- ArgoCD syncs infrastructure changes automatically
- Training jobs require manual sync for safety

### 3. Monitoring
```bash
# Check deployment status
./argocd/deployment-ops.sh status

# Monitor in ArgoCD dashboard
# http://<gpu-host>:30080
```

### 4. Rollback if Needed
```bash
# Create snapshot before risky change
./argocd/deployment-ops.sh snapshot "before-gpu-config-change"

# If issues occur, rollback
./argocd/deployment-ops.sh restore "before-gpu-config-change"
```

## 🚨 Emergency Procedures

### Complete Infrastructure Recovery
```bash
# 1. Check available snapshots
ls argocd/snapshots/

# 2. Restore from last known good snapshot
./argocd/deployment-ops.sh restore "last-known-good"

# 3. Force sync all applications
for app in ray-cluster-gpu sedd-training-jobs sedd-monitoring; do
    ./argocd/deployment-ops.sh sync $app
done
```

### Manual Override
```bash
# If ArgoCD is not responding, deploy directly
kubectl apply -k kustomize/base/ray-only/
```

## 🔗 Integration Points

### Gitea Webhook Configuration
- **URL**: http://argocd-server.argocd.svc.cluster.local:80/api/webhook
- **Secret**: diffusion-model-webhook
- **Events**: Push, Pull Request

### Service Discovery
- **ArgoCD**: argocd-server.argocd.svc.cluster.local
- **Gitea**: gitea.gitea.svc.cluster.local:3000
- **Ray**: sedd-ray-head-service.ray-cluster.svc.cluster.local

## 📝 Best Practices

1. **Always snapshot before major changes**
2. **Use descriptive commit messages**
3. **Test changes in development branch first**
4. **Monitor ArgoCD dashboard during deployments**
5. **Keep deployment history clean and documented**

## 🛠 Troubleshooting

### ArgoCD Not Syncing
```bash
# Check application status
kubectl get applications -n argocd

# Check ArgoCD server logs
kubectl logs deployment/argocd-server -n argocd

# Manual sync
./argocd/deployment-ops.sh sync <app-name>
```

### Gitea Webhook Issues
```bash
# Check webhook configuration in Gitea UI
# http://<gpu-host>:30300

# Test webhook manually
curl -X POST http://argocd-server.argocd.svc.cluster.local:80/api/webhook \
  -H "Content-Type: application/json" \
  -d '{"repository": {"clone_url": "http://gitea.gitea.svc.cluster.local:3000/gitea/diffusion_model.git"}}'
```

This GitOps setup provides complete deployment tracking and rollback capabilities for your SEDD training infrastructure!
