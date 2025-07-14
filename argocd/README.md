# ArgoCD Setup for SEDD Training

ArgoCD provides GitOps-based continuous deployment for our SEDD training infrastructure.

## Benefits of Using ArgoCD

1. **GitOps Workflow**: All changes tracked in Git
2. **Automated Sync**: Kubernetes cluster stays in sync with Git repo
3. **Self-Healing**: Automatically fixes configuration drift
4. **Rollback**: Easy rollback to previous versions
5. **Multi-Environment**: Manage dev/staging/prod from one place

## Installation

```bash
# Create namespace
kubectl create namespace argocd

# Install ArgoCD
kubectl apply -n argocd -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml

# Wait for pods to be ready
kubectl wait --for=condition=Ready pods --all -n argocd --timeout=300s

# Expose ArgoCD server
kubectl patch svc argocd-server -n argocd -p '{"spec": {"type": "NodePort"}}'

# Get initial admin password
kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath="{.data.password}" | base64 -d
```

## Access ArgoCD

```bash
# Port forward (alternative to NodePort)
kubectl port-forward svc/argocd-server -n argocd 8080:443

# Access at https://localhost:8080
# Username: admin
# Password: (from command above)
```

## Deploy Our Applications

```bash
# Apply our SEDD applications
kubectl apply -f argocd/sedd-training-app.yaml
```

## ArgoCD Structure for SEDD

```
argocd/
├── sedd-training-app.yaml      # Main infrastructure
├── sedd-monitoring-app.yaml    # Monitoring stack
└── sedd-experiments-app.yaml   # Training experiments

k8s/
├── infrastructure/             # Core services (Ray, MLflow, etc.)
├── monitoring/                 # Prometheus, Grafana
└── training-jobs/             # Individual training runs
    ├── phase1-foundation/
    ├── phase2-memory/
    └── phase3-multimodal/
```

## Workflow with ArgoCD

1. **Development**: Make changes locally
2. **Test**: Run `kubectl apply --dry-run`
3. **Commit**: Push to Git
4. **Deploy**: ArgoCD automatically syncs
5. **Monitor**: Check ArgoCD UI for status

## Training Job Management

Create a new training job:

```yaml
# k8s/training-jobs/phase1-foundation/job-20250713.yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: sedd-phase1-20250713
  labels:
    experiment: phase1
    date: "2025-07-13"
spec:
  template:
    spec:
      containers:
      - name: training
        image: sedd-training:latest
        command: ["python", "train_sedd_cluster.py"]
        args:
        - --config=/configs/sedd_phase1.yaml
        - --ray-address=ray://ray-head:10001
        env:
        - name: MLFLOW_TRACKING_URI
          value: http://mlflow-server:5000
```

ArgoCD will:
- Automatically deploy new jobs when committed
- Track job status
- Clean up completed jobs (if configured)
- Maintain history of all runs

## Best Practices

1. **Separate Apps**: Different apps for infrastructure vs experiments
2. **Namespace Isolation**: Use namespaces for different phases
3. **Resource Limits**: Set appropriate limits in manifests
4. **Secret Management**: Use Sealed Secrets or external secret operators
5. **Monitoring**: Integrate ArgoCD metrics with Prometheus

## Integration with Our Stack

- **Ray Cluster**: Managed as infrastructure app
- **MLflow**: Deployed and tracked by ArgoCD
- **Training Jobs**: Each phase as separate application
- **Monitoring**: Prometheus scrapes ArgoCD metrics

This setup gives us:
- Complete audit trail of all deployments
- Easy rollback of failed experiments
- Automatic recovery from failures
- Clear separation of concerns
