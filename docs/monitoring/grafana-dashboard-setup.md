# Grafana Dashboard Setup for Ray Cluster Monitoring

## Overview
This guide covers the setup and restoration of Grafana dashboards for monitoring Ray cluster training jobs.

## Dashboard Configuration Files

### 1. Ray Cluster Overview Dashboard
- **File**: `k8s/grafana-ray-dashboards.json`
- **UID**: `ray-cluster-overview`
- **Panels**:
  - CPU Utilization (%)
  - Memory Usage (bytes)
  - GPU Availability (count)
  - Cluster Nodes (active/pending/failed)
  - Summary stats (Total CPUs, Memory, GPUs, Active Nodes)

### 2. GPU Utilization Dashboard (created by script)
- **UID**: `gpu-utilization`
- **Panels**:
  - GPU Utilization % per GPU
  - GPU Memory Usage (MB) per GPU

## Quick Setup

### Step 1: Import Dashboards
```bash
# Run the import script
./scripts/import-grafana-dashboards.sh

# This will:
# 1. Create/verify Prometheus datasource
# 2. Import Ray Cluster Overview dashboard
# 3. Import GPU Utilization dashboard
```

### Step 2: Verify Metrics
```bash
# Check if Ray metrics are being exported
./scripts/verify-ray-metrics.sh

# This will:
# 1. Check Ray cluster status
# 2. Verify metrics endpoint
# 3. Check Prometheus configuration
# 4. Create ServiceMonitor if needed
```

## Manual Dashboard Import

If the script fails, you can manually import dashboards:

1. **Access Grafana**: http://<gpu-host>:30301
   - Default credentials: admin/admin

2. **Add Prometheus Data Source**:
   - Go to Configuration → Data Sources
   - Click "Add data source"
   - Select Prometheus
   - URL: `http://prometheus-server.monitoring.svc.cluster.local`
   - Click "Save & Test"

3. **Import Dashboard**:
   - Go to Create → Import
   - Upload `k8s/grafana-ray-dashboards.json`
   - Select the Prometheus datasource
   - Click Import

## Key Metrics to Monitor

### Ray Cluster Metrics
- `ray_node_cpu_utilization`: CPU usage per node (0-1)
- `ray_node_mem_used`: Memory used in bytes
- `ray_node_mem_available`: Memory available in bytes
- `ray_node_gpus_available`: Number of GPUs available
- `ray_node_gpus_utilization`: GPU utilization (0-1)
- `ray_cluster_active_nodes`: Number of active nodes
- `ray_cluster_pending_nodes`: Number of pending nodes
- `ray_cluster_failed_nodes`: Number of failed nodes

### Training Metrics (via MLflow)
- `train_loss`: Training loss over time
- `perplexity`: Model perplexity
- `learning_rate`: Current learning rate
- `gpu_memory_used`: GPU memory usage per device
- `ce_loss`: Cross-entropy loss component
- `entropy_loss`: Entropy regularization loss

## Troubleshooting

### No Data in Dashboards

1. **Check Ray Metrics Export**:
   ```bash
   # Get Ray head pod
   RAY_HEAD=$(kubectl get pods -n ray-cluster -l ray.io/node-type=head -o jsonpath='{.items[0].metadata.name}')
   
   # Check metrics endpoint
   kubectl exec -n ray-cluster $RAY_HEAD -- curl -s http://localhost:8080/metrics | grep ray_
   ```

2. **Check Prometheus Targets**:
   - Go to Prometheus UI: http://<gpu-host>:30090
   - Status → Targets
   - Look for ray-cluster endpoints

3. **Restart Ray with Metrics**:
   ```bash
   # Delete and recreate Ray cluster
   kubectl delete raycluster -n ray-cluster --all
   kubectl apply -f k8s/raycluster-scaled.yaml
   ```

### Dashboard Shows "N/A"

1. **Verify Query Syntax**:
   - Edit panel → Query tab
   - Test query in Prometheus directly
   - Common queries:
     ```promql
     ray_node_cpu_utilization * 100  # CPU %
     ray_node_mem_used / 1024 / 1024 / 1024  # Memory GB
     sum(ray_node_gpus_available)  # Total GPUs
     ```

2. **Check Time Range**:
   - Ensure time range includes when Ray was running
   - Try "Last 5 minutes" for recent data

### Permission Errors

1. **Reset Grafana Admin Password**:
   ```bash
   # Get Grafana pod
   GRAFANA_POD=$(kubectl get pods -n monitoring -l app.kubernetes.io/name=grafana -o jsonpath='{.items[0].metadata.name}')
   
   # Reset password
   kubectl exec -n monitoring $GRAFANA_POD -- grafana-cli admin reset-admin-password newpassword
   ```

## Custom Queries

### Multi-GPU Training Monitoring
```promql
# GPU utilization by worker
ray_node_gpus_utilization{ray_node_type="worker"} * 100

# Memory per GPU (if available)
ray_node_gpu_memory_used{gpu_id=~"0|1"}

# Workers with GPUs
count(ray_node_gpus_available{ray_node_type="worker"} > 0)
```

### Training Progress
```promql
# Training speed (tokens/sec) - requires custom metric
rate(training_tokens_processed[5m])

# Batch processing time
histogram_quantile(0.95, rate(batch_processing_seconds_bucket[5m]))
```

## Backup and Restore

### Export All Dashboards
```bash
# Export to file
curl -u admin:admin http://<gpu-host>:30301/api/dashboards/db/ray-cluster-overview > ray-dashboard-backup.json
```

### Restore from Backup
```bash
# Import from file
curl -X POST -u admin:admin \
  -H "Content-Type: application/json" \
  -d @ray-dashboard-backup.json \
  http://<gpu-host>:30301/api/dashboards/db
```

## Integration with Training Pipeline

The dashboards are designed to work with:
1. **Ray Cluster**: Provides cluster-level metrics
2. **MLflow**: Provides training-specific metrics
3. **Prometheus**: Collects and stores metrics
4. **Training Scripts**: Should log custom metrics

To add custom metrics from training:
```python
# In training script
import ray
from ray.util.metrics import Counter, Gauge

# Create metrics
tokens_counter = Counter("training_tokens_processed", "Total tokens processed")
gpu_memory_gauge = Gauge("training_gpu_memory_mb", "GPU memory used in MB")

# Update during training
tokens_counter.inc(batch_size * seq_length)
gpu_memory_gauge.set(torch.cuda.memory_allocated() / 1024 / 1024)
```

## Next Steps

1. Import dashboards using the provided script
2. Start multi-GPU training to generate metrics
3. Monitor training progress in real-time
4. Customize dashboards based on your needs
5. Set up alerts for critical metrics (GPU utilization < 80%, OOM errors, etc.)