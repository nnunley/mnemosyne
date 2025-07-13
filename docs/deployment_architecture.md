# Ray Cluster Deployment Architecture

## Current Setup

### Dependency Management
We've implemented proper dependency handling using Kubernetes patterns:

1. **Init Containers**:
   - Ray workers wait for Ray head to be ready
   - Training job waits for entire cluster to be ready
   - Uses custom Python script to check socket connectivity

2. **Readiness/Liveness Probes**:
   - Ray head has TCP probes on port 6379
   - Ensures service endpoints are only added when ready

3. **Service Dependencies**:
   ```yaml
   Ray Head (starts first)
   ↓
   Ray Head Service (created when head is ready)
   ↓
   Ray Workers (init container waits for head service)
   ↓
   Training Job (init container waits for full cluster)
   ```

### Issues Encountered

1. **Docker Image Loading**:
   - Pre-built 6.9GB image exists on Linux workstation
   - MicroK8s registry connection issues
   - Currently falling back to runtime installation

2. **Ray Connection**:
   - Fixed: Changed from `localhost:10001` to `sedd-ray-head-service:10001`
   - Workers now properly connect to head via service discovery

3. **Missing Dependencies**:
   - Added numpy to resolve PyTorch warnings
   - All dependencies now installed in correct order

### Next Steps

1. **Option A: Fix Registry Push**
   ```bash
   # On Linux workstation, configure Docker daemon:
   sudo nano /etc/docker/daemon.json
   # Add: {"insecure-registries": ["<gpu-host>:32000"]}
   sudo systemctl restart docker

   # Then push image:
   docker push <gpu-host>:32000/sedd-ray-worker:latest
   ```

2. **Option B: Direct Image Import**
   ```bash
   # On Linux workstation:
   docker save sedd-ray-worker:latest | sudo microk8s ctr image import -
   ```

3. **Option C: Use Docker Hub**
   ```bash
   # Tag and push to Docker Hub
   docker tag sedd-ray-worker:latest yourusername/sedd-ray-worker:latest
   docker push yourusername/sedd-ray-worker:latest
   ```

### Current Status
- ✅ Dependency ordering implemented
- ✅ Service discovery working
- ✅ GPU allocation configured
- 🔄 Runtime installation in progress (slow but functional)
- ❌ Pre-built image not yet loaded

### Monitoring Commands
```bash
# Watch deployment progress
kubectl get pods -n ray-cluster -w

# Check Ray head logs
kubectl logs -n ray-cluster deployment/sedd-ray-head -f

# Check init container status
kubectl logs -n ray-cluster <pod-name> -c wait-for-ray-head

# Access Ray dashboard
open http://<gpu-host>:30265
```
