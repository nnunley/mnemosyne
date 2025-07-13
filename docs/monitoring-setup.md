# Monitoring Setup for Ray Cluster

## Current Status

### ✅ **Deployed Services**

1. **MLflow** (http://<gpu-host>:30500)
   - Status: ✅ Running
   - Experiment tracking working
   - Connected to SeaweedFS for artifact storage

2. **Ray Cluster**
   - Dashboard: http://<gpu-host>:30268
   - Client: ray://<gpu-host>:30004
   - Status: ✅ Running (head + 2 workers)
   - Metrics export enabled on port 8080

3. **SeaweedFS**
   - S3 API: http://<gpu-host>:30933
   - Status: ✅ Running
   - Used for shared storage

4. **Prometheus** (http://<gpu-host>:30090)
   - Status: ⏳ Starting
   - Configured to scrape Ray metrics
   - Service discovery for workers

5. **Grafana** (http://<gpu-host>:30301)
   - Status: ⏳ Starting
   - Ray dashboard pre-configured
   - Connected to Prometheus

6. **Aim** (http://<gpu-host>:30480)
   - Status: ⏳ Pending (PVC issue)
   - Fixed initialization problem
   - Needs storage provisioning

### ⚠️ **Known Issues**

1. **Python Version Mismatch**
   - Ray cluster: Python 3.11
   - Local environment: Python 3.13
   - Solution: Use containerized training or matching Python version

2. **Aim Storage**
   - PVC not bound (no default storage class)
   - Solution: Enable MicroK8s hostpath storage or use emptyDir

3. **Container Image Pull Times**
   - Large images taking time to download
   - Solution: Pre-pull images or use local registry

### 📊 **Monitoring Architecture**

```
┌─────────────────┐
│   Training Job  │
├─────────────────┤
│ • MLflow logs   │
│ • Ray metrics   │
│ • Aim tracking  │
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
┌───▼──┐  ┌──▼────┐
│MLflow│  │  Ray  │
│      │  │Metrics│
└───┬──┘  └──┬────┘
    │        │
┌───▼────────▼───┐
│  Prometheus    │
│  Time Series   │
└────────┬───────┘
         │
    ┌────▼────┐
    │ Grafana │
    │Dashboard│
    └─────────┘
```

### 🚀 **Next Steps**

1. **Fix Aim Storage**
   ```bash
   microk8s enable hostpath-storage
   # OR modify Aim deployment to use emptyDir
   ```

2. **Verify Prometheus Scraping**
   ```bash
   curl http://<gpu-host>:30090/targets
   ```

3. **Access Grafana Dashboard**
   - URL: http://<gpu-host>:30301
   - User: admin
   - Password: admin

4. **Run Training with Full Monitoring**
   ```bash
   python scripts/train-with-monitoring.py
   ```

### 📝 **Configuration Files**

- Ray cluster: `kustomize/overlays/prod/ray-cluster-direct.yaml`
- Prometheus: `infrastructure/k8s/prometheus-ray.yaml`
- Grafana: `infrastructure/k8s/grafana-ray.yaml`
- Aim: `infrastructure/k8s/aim-fixed.yaml`

### 🔧 **Useful Commands**

```bash
# Check all monitoring services
kubectl get pods -n monitoring
kubectl get pods -n aim-tracking
kubectl get pods -n mlflow

# View Ray metrics
curl http://<gpu-host>:30268/metrics

# Check Prometheus targets
curl http://<gpu-host>:30090/api/v1/targets

# Restart services if needed
kubectl rollout restart deployment -n monitoring
```
