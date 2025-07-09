# Kubernetes Infrastructure Updates

## Overview
Updated the Kubernetes deployment to use environment variables from a centralized configuration file and moved Redis to run inside the Kubernetes cluster for better self-containment.

## Changes Made

### 1. Environment Variable Configuration
- Created `.env.cluster` as the single source of truth for all cluster configuration
- All scripts now source this file for consistent configuration
- Environment variables include:
  - Linux workstation connection details
  - NAS/MinIO storage endpoints
  - Kubernetes cluster settings
  - Docker image names and registry details

### 2. Redis Deployment
- Moved Redis from external NAS to inside Kubernetes cluster
- Benefits:
  - Self-contained deployment
  - Kubernetes manages Redis lifecycle
  - Better service discovery using Kubernetes DNS
  - No external dependencies

### 3. Pre-built Docker Images
- Updated all Kubernetes manifests to use pre-built `sedd-ray-worker:latest` image
- Removed runtime package installations from containers
- Added `imagePullPolicy: IfNotPresent` to use local images
- Image contains all dependencies: Ray, PyTorch, NumPy, etc.

### 4. ConfigMap Integration
- Created `configmap-env.yaml` for cluster-wide environment variables
- All pods now use `envFrom` to load configuration from ConfigMap
- Centralized configuration management

### 5. Scripts Updated
- `import-existing-image.sh`: Import Docker images directly into MicroK8s
- `build-on-linux.sh`: Build and import without Mac transfer
- All scripts use environment variables from `.env.cluster`

## File Structure

```
.env.cluster                          # Central configuration file
kustomize/base/
├── kustomization.yaml               # Updated to include new resources
├── ray-cluster-with-deps.yaml       # Updated to use pre-built images
├── redis-deployment.yaml            # New: Redis in Kubernetes
└── configmap-env.yaml              # New: Environment ConfigMap

scripts/setup/
├── import-existing-image.sh         # New: Import existing images
└── generate-manifests.sh           # Uses environment variables

docker/
└── build-on-linux.sh               # Updated: Direct MicroK8s import
```

## Deployment Steps

1. **Import Docker Image** (if already built):
   ```bash
   ./scripts/setup/import-existing-image.sh
   ```

2. **Or Build and Import**:
   ```bash
   ./docker/build-on-linux.sh
   ```

3. **Deploy to Kubernetes**:
   ```bash
   kubectl apply -k kustomize/base
   ```

## Environment Variables

Key variables in `.env.cluster`:
- `LINUX_HOST`: Linux workstation IP
- `DOCKER_IMAGE_FULL`: sedd-ray-worker:latest
- `MINIO_ENDPOINT`: NAS MinIO storage
- `REDIS_ENDPOINT`: Now internal (sedd-redis-service:6379)

## Benefits

1. **Simplified Deployment**: Everything configured in one place
2. **Self-Contained**: Redis runs inside cluster
3. **Faster Startup**: Pre-built images, no runtime installs
4. **Better Maintainability**: Central configuration file
5. **Consistent Environment**: All components use same config

## Next Steps

1. Deploy Weights & Biases integration
2. Add persistent storage for Redis if needed
3. Set up monitoring dashboard
4. Scale workers based on GPU availability
