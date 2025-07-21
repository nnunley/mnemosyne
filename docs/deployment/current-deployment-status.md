# Current Deployment Status

## Kubernetes Infrastructure

### Cluster Configuration
- **Platform**: k3s on Linux workstation
- **Host**: <gpu-host> (ndn-master)
- **Hardware**: 16 CPU cores, 64GB RAM, 2x NVIDIA GPUs (RTX 4070 Ti + RTX 3090)
- **Config**: `~/.kube/k3s-workstation-config`

### Ray Cluster
- **Deployment**: KubeRay operator with runtime dependency installation
- **Ray Version**: 2.47.1 (Python 3.11)
- **Architecture**:
  - Head Node: 4 CPUs, 8Gi RAM, auto-scaling enabled
  - GPU Workers: 0-1 auto-scaling workers with NVIDIA runtime
  - Dependencies: PyTorch, Transformers, MLflow installed via init containers
- **Access**:
  - Ray Client: `ray://<gpu-host>:31010`
  - Ray Dashboard: http://<gpu-host>:31011
- **Status**: Active with runtime dependency installation

### Storage Services
- **SeaweedFS**: S3-compatible object storage
  - Internal: `seaweedfs-s3.seaweedfs.svc.cluster.local:8333`
  - Used for model checkpoints, artifacts, metrics
- **Redis**: Cache and coordination
  - Internal: `sedd-redis-service.ray-cluster.svc.cluster.local:6379`
- **Docker Registry**: Container images
  - NAS: `as6604t-b9cb.local:5100`

### Monitoring Stack
1. **MLflow** (http://<gpu-host>:30500)
   - ML lifecycle management
   - Model registry with SeaweedFS backend
   - SQLite metadata storage

2. **Grafana** (http://<gpu-host>:30301)
   - Ray cluster dashboards
   - Real-time performance monitoring
   - Prometheus integration

3. **Prometheus** (http://<gpu-host>:30090)
   - Ray cluster metrics collection
   - Service discovery for workers
   - Time-series storage

4. **Aim** (http://<gpu-host>:30480)
   - Real-time experiment tracking
   - Internal API: `aim://aim-server.aim-tracking.svc.cluster.local:53800`

5. **ArgoCD** (http://<gpu-host>:30080)
   - GitOps deployment automation
   - Kubernetes manifest management

## Quick Commands

```bash
# Deploy Ray cluster
kubectl apply -k k8s/kustomize/base/raycluster

# Check Ray cluster status
kubectl get raycluster sedd-ray-cluster -n ray-cluster
kubectl get pods -n ray-cluster

# Submit job to Ray
ray job submit --address http://<gpu-host>:31010 -- python train.py

# Access dashboards
open http://<gpu-host>:31011  # Ray Dashboard
open http://<gpu-host>:30500  # MLflow
open http://<gpu-host>:30301  # Grafana

# Check dependency installation
kubectl logs sedd-ray-cluster-head -n ray-cluster -c install-deps

# Delete Ray cluster
kubectl delete raycluster sedd-ray-cluster -n ray-cluster
```

## Deployment Method
- **Infrastructure as Code**: Kustomize
- **Base Config**: `k8s/kustomize/base/raycluster/`
- **Overlays**: Production configurations in `k8s/kustomize/overlays/production/`
- **Build System**: Kaniko for in-cluster container builds (optional)
