# Monitoring Stack Consolidation Guide

## Problem
- Grafana NodePort keeps changing between deployments
- Multiple Grafana replicasets causing confusion
- Inconsistent access URLs in documentation

## Solution

### 1. Stabilize the Monitoring Stack
```bash
# Run the stabilization script to fix everything
./scripts/stabilize-monitoring-stack.sh

# This will:
# - Clean up old replicasets
# - Set Grafana to stable NodePort 30301
# - Configure Prometheus to scrape Ray metrics
# - Reset Grafana admin password to 'admin'
# - Create Prometheus datasource
```

### 2. Stable Access URLs
After stabilization, these URLs will always work:
- **Grafana**: http://<gpu-host>:30301 (admin/admin)
- **Prometheus**: http://<gpu-host>:30090
- **Ray Dashboard**: http://<gpu-host>:31266
- **MLflow**: http://<gpu-host>:30500

### 3. Import Dashboards
```bash
# The import script now auto-detects the correct port
./scripts/import-grafana-dashboards.sh

# This creates:
# - Ray Cluster Overview dashboard
# - GPU Utilization dashboard
```

### 4. Verify Everything Works
```bash
# Check Ray metrics are being scraped
./scripts/verify-ray-metrics.sh

# Check training status
./scripts/check_training_status.sh
```

## Architecture

### Current Setup
```
monitoring namespace:
├── grafana (deployment)
│   └── Service: NodePort 30301 → 3000
├── prometheus (deployment)
│   └── Service: NodePort 30090 → 9090
└── kube-state-metrics (deployment)
    └── Service: ClusterIP

ray-cluster namespace:
├── Ray head pod → metrics on :8080
└── Ray worker pods → metrics on :8080
```

### Prometheus Scrape Configuration
```yaml
scrape_configs:
- job_name: 'ray-cluster'
  kubernetes_sd_configs:
  - role: pod
    namespaces:
      names: [ray-cluster]
  relabel_configs:
  - source_labels: [__meta_kubernetes_pod_label_ray_io_node_type]
    action: keep
    regex: head
  - replacement: $1:8080
    target_label: __address__
```

## Troubleshooting

### If Grafana Port Changes Again
```bash
# Force it back to 30301
kubectl patch svc grafana -n monitoring --type='json' \
  -p='[{"op": "replace", "path": "/spec/ports/0/nodePort", "value": 30301}]'
```

### If No Ray Metrics Appear
```bash
# 1. Check Ray is exposing metrics
RAY_HEAD=$(kubectl get pods -n ray-cluster -l ray.io/node-type=head -o jsonpath='{.items[0].metadata.name}')
kubectl exec -n ray-cluster $RAY_HEAD -- curl -s localhost:8080/metrics | grep ray_

# 2. Check Prometheus targets
# Go to http://<gpu-host>:30090/targets
# Look for ray-cluster job

# 3. Restart Prometheus
kubectl rollout restart deployment prometheus -n monitoring
```

### If Dashboards Are Lost
```bash
# Re-import them
./scripts/import-grafana-dashboards.sh

# Or manually import from:
# - k8s/grafana-ray-dashboards.json
```

## Maintenance

### Backup Dashboards
```bash
# Export all dashboards
for uid in $(curl -s -u admin:admin http://<gpu-host>:30301/api/search | jq -r '.[].uid'); do
  curl -s -u admin:admin http://<gpu-host>:30301/api/dashboards/uid/$uid \
    > backup-dashboard-$uid.json
done
```

### Update Prometheus Config
```bash
# Edit the ConfigMap
kubectl edit configmap prometheus-config -n monitoring

# Restart Prometheus
kubectl rollout restart deployment prometheus -n monitoring
```

## Best Practices

1. **Always use NodePort 30301** for Grafana in documentation
2. **Run stabilization script** after cluster restarts
3. **Keep dashboard JSON files** in version control
4. **Monitor the monitoring** - check Prometheus targets regularly
5. **Use stable service names** in internal references
