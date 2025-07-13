# Infrastructure as Code for Diffusion Model Training

This directory contains all infrastructure configuration for the diffusion model training cluster.

## Overview

- **Kubernetes**: MicroK8s cluster for container orchestration
- **Build System**: Kaniko for in-cluster container builds
- **Monitoring**: Aim, MLflow, and Grafana for experiment tracking
- **Storage**: SeaweedFS for distributed S3-compatible storage
- **Compute**: Ray cluster with autoscaling for distributed training
- **IaC Tools**: Terraform and Kustomize for declarative infrastructure

## Directory Structure

```
infrastructure/
├── terraform/          # Terraform configurations
├── kustomize/         # Kustomize base and overlays
├── kaniko/            # Kaniko build configurations
├── scripts/           # Helper scripts
└── docs/              # Additional documentation
```

## Quick Start

### 1. Deploy with Terraform

```bash
cd infrastructure/terraform
terraform init
terraform plan
terraform apply
```

### 2. Deploy with Kustomize

```bash
# Deploy base infrastructure
kubectl apply -k infrastructure/kustomize/base/

# Deploy with autoscaling overlay
kubectl apply -k infrastructure/kustomize/overlays/autoscaling/
```

### 3. Build Images with Kaniko

```bash
# Trigger a build
./scripts/kaniko-build.sh

# Or use the build job
kubectl create job --from=cronjob/scheduled-image-build manual-build -n builds
```

## Service Endpoints

### External Access
- **Aim UI**: http://<gpu-host>:30480
- **MLflow UI**: http://<gpu-host>:30500
- **Grafana**: http://<gpu-host>:30300
- **Ray Dashboard**: http://<gpu-host>:30265

### Internal Kubernetes DNS
- **Aim Tracking**: `aim://aim-server.monitoring.svc.cluster.local:53800`
- **MLflow Tracking**: `http://mlflow-server.monitoring.svc.cluster.local:5000`
- **SeaweedFS S3**: `http://seaweedfs-s3.storage.svc.cluster.local:8333`
- **Redis**: `redis://redis.storage.svc.cluster.local:6379`

## Kaniko Image Builds

### Manual Build
```bash
export DOCKERFILE=docker/Dockerfile.ray-worker
export IMAGE_NAME=sedd-ray-worker
export TAG=latest
./scripts/kaniko-build.sh
```

### Scheduled Builds
The system automatically builds images daily at 2 AM. Modify the schedule in:
- Terraform: `infrastructure/terraform/kaniko.tf`
- Kustomize: `infrastructure/kustomize/base/builds/kaniko/cronjob.yaml`

### Build Configuration
Edit build settings in:
- Registry URL: `.env.cluster`
- Cache settings: `kaniko-build-config` ConfigMap
- Resource limits: Adjust in Terraform/Kustomize files

## Monitoring Stack

### Aim
- Beautiful experiment tracking
- Real-time metrics visualization
- Supports distributed training

### MLflow
- Complete ML lifecycle management
- Model registry
- Artifact storage via SeaweedFS

### Grafana
- Custom dashboards
- Prometheus metrics
- Ray cluster monitoring

## Storage

### SeaweedFS
- S3-compatible API
- Distributed file storage
- Used for:
  - Model checkpoints
  - Training artifacts
  - Metrics storage

### Redis
- Ray cluster coordination
- Distributed locking
- Cache layer

## Customization

### Environment-specific Overlays
Create new overlays in `kustomize/overlays/` for different environments:

```yaml
# kustomize/overlays/staging/kustomization.yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization

bases:
  - ../../base

patchesStrategicMerge:
  - reduce-resources.yaml

configMapGenerator:
  - name: env-config
    literals:
      - ENVIRONMENT=staging
```

### Terraform Variables
Override defaults in `terraform.tfvars`:

```hcl
environment = "staging"
registry_url = "my-registry.com"
git_repo = "github.com/myorg/myrepo"
```

## Maintenance

### Update All Services
```bash
# With Terraform
terraform apply -auto-approve

# With Kustomize
kubectl apply -k infrastructure/kustomize/base/
```

### Clean Up
```bash
# Remove all resources
terraform destroy

# Or with kubectl
kubectl delete -k infrastructure/kustomize/base/
```

## Troubleshooting

### Check Build Logs
```bash
kubectl logs -n builds -l app=kaniko-builder
```

### Monitor Services
```bash
# Check all pods
kubectl get pods --all-namespaces

# Check specific service
kubectl describe svc aim-server -n monitoring
```

### Debug Kaniko Builds
```bash
# Run build with debug verbosity
kubectl edit job <build-job-name> -n builds
# Add: --verbosity=debug to args
```
