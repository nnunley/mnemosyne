# MLOps Dashboards Guide

## Overview

This guide covers the comprehensive MLOps/LLMOps dashboards available for monitoring model training in production.

## Available Dashboards

### 1. MLOps Training Dashboard (Comprehensive)
- **UID**: `mlops-training`
- **File**: `monitoring/mlops-training-dashboard.json`
- **Purpose**: Complete MLOps view with all essential metrics

#### Panels Include:
- **Training Overview**: Epoch, progress %, perplexity, learning rate
- **Loss Metrics**: Training/validation loss with component breakdown
- **GPU Resources**: Utilization and memory usage per GPU
- **Training Performance**: Tokens/sec, batch processing time
- **Model Quality**: MAUVE score, BLEU score, generation diversity
- **Memory Bank**: Utilization and surprise threshold (Mnemosyne)
- **Gradient Statistics**: Norm and clipping ratio
- **System Health**: Ray cluster status, checkpointing

### 2. Ray Cluster Overview
- **UID**: `ray-cluster-overview`
- **File**: `k8s/grafana-ray-dashboards.json`
- **Focus**: Infrastructure and cluster health

### 3. SEDD Training Progress
- **UID**: `sedd-training`
- **File**: `monitoring/sedd-training-dashboard-fixed.json`
- **Focus**: SEDD-specific metrics and loss components

## Deployment

### Quick Setup
```bash
# Deploy the comprehensive MLOps dashboard
./scripts/deploy-mlops-dashboard.sh

# Deploy MLflow-Prometheus bridge for metrics export
./scripts/deploy-mlflow-bridge.sh

# Import all dashboards
./scripts/import-grafana-dashboards.sh
```

### Manual Import
1. Access Grafana: http://<gpu-host>:30301
2. Go to Dashboards → Import
3. Upload the JSON file or paste contents
4. Select Prometheus as data source

## Metrics Architecture

### Data Flow
```
Training Script(s)
    ↓
MLflow (Multiple Experiments)
    ↓
MLflow-Prometheus Bridge (Tracks All Active Runs)
    ↓
Prometheus (Metrics Storage with Labels)
    ↓
Grafana (Multi-Experiment Visualization)
```

### Multi-Experiment Tracking

The MLflow-Prometheus bridge now supports tracking ALL active experiments simultaneously:

#### Default Behavior (Track All)
```bash
# Deploy without specifying experiment name
./scripts/deploy-mlflow-bridge.sh
```
This will track ALL active training runs across ALL experiments in MLflow.

#### Single Experiment Mode (Optional)
```bash
# To track only a specific experiment
kubectl set env deployment/mlflow-prometheus-bridge \
  EXPERIMENT_NAME="mnemosyne-training" \
  -n monitoring
```

#### Benefits
- **Unified View**: See all active training runs in one dashboard
- **Experiment Comparison**: Compare metrics across different experiments
- **No Configuration Changes**: Works automatically with any new experiments
- **Labeled Metrics**: Each metric includes experiment_name and run_id labels

### Key Metrics for MLOps

#### Training Progress
- `mlflow_metric_epoch`: Current training epoch
- `mlflow_metric_step`: Current training step
- `mlflow_metric_total_steps`: Total steps planned
- Progress % = (step / total_steps) * 100

#### Loss Tracking
- `mlflow_metric_train_loss`: Overall training loss
- `mlflow_metric_val_loss`: Validation loss
- `mlflow_metric_score_entropy_loss`: SEDD-specific loss
- `mlflow_metric_kl_divergence`: KL divergence component

#### Model Quality
- `mlflow_metric_perplexity`: Lower is better
- `mlflow_metric_mauve_score`: Generation quality (0-1)
- `mlflow_metric_bleu_score`: Translation quality
- `mlflow_metric_distinct_1`: Vocabulary diversity

#### Performance Metrics
- `mlflow_metric_tokens_processed`: Total tokens
- `mlflow_metric_batch_time_ms`: Processing time
- Throughput = tokens_processed / time

#### GPU Monitoring
- `ray_node_gpus_utilization`: GPU usage (0-1)
- `nvidia_smi_memory_used_bytes`: Memory usage
- `mlflow_metric_gpu_memory_gb`: Training memory

## Best Practices for MLOps Monitoring

### 1. Early Warning Indicators
Set alerts for:
- GPU utilization < 80% (inefficient)
- Training loss not decreasing for 30 min
- Memory usage > 90% (OOM risk)
- Gradient explosion (norm > threshold)

### 2. Experiment Comparison
Use MLflow UI alongside Grafana:
- MLflow: Compare runs, hyperparameters
- Grafana: Real-time monitoring, system health

### 3. Performance Optimization
Monitor these ratios:
- GPU efficiency = GPU time / Total time
- Memory efficiency = Used / Allocated
- Throughput stability = σ(tokens/sec) / μ(tokens/sec)

### 4. Quality Tracking
Track trends over time:
- Perplexity should decrease
- MAUVE score should increase
- Loss components should balance

## Troubleshooting

### No Data in Dashboard
1. Check MLflow is logging metrics:
   ```bash
   curl http://<gpu-host>:30500/api/2.0/mlflow/experiments/list
   ```

2. Verify bridge is running:
   ```bash
   kubectl logs -n monitoring -l app=mlflow-prometheus-bridge
   ```

3. Check Prometheus targets:
   http://<gpu-host>:30090/targets

### Missing Metrics
Ensure training script logs all metrics:
```python
mlflow.log_metrics({
    "train_loss": loss.item(),
    "perplexity": torch.exp(loss).item(),
    "learning_rate": optimizer.param_groups[0]['lr'],
    "gpu_memory_gb": torch.cuda.memory_allocated() / 1e9,
    "tokens_processed": total_tokens,
    "batch_time_ms": batch_time * 1000
})
```

### Performance Issues
- Reduce Grafana refresh rate (10s → 30s)
- Limit time range (3h → 1h)
- Use query caching in Prometheus

## Integration with CI/CD

### Automated Monitoring
```yaml
# In your training pipeline
steps:
  - name: Start Training
    run: python train.py --experiment mnemosyne-training
  
  - name: Monitor Progress
    run: |
      # Check training is progressing
      python scripts/check_training_progress.py \
        --min-gpu-util 0.8 \
        --max-loss-stagnation 30
```

### Export Reports
```bash
# Generate training report
python scripts/export_training_report.py \
  --experiment mnemosyne-training \
  --output reports/training_$(date +%Y%m%d).pdf
```

## Advanced Features

### Custom Metrics
Add domain-specific metrics:
```python
# In training script
mlflow.log_metric("code_compile_rate", compile_success / total_samples)
mlflow.log_metric("syntax_error_rate", syntax_errors / total_samples)
```

### Multi-Experiment View
Create dashboard variables for:
- Experiment selection
- Run comparison
- Time range templates

### Alerting Rules
Configure Grafana alerts:
```yaml
alert: TrainingStalled
expr: rate(mlflow_metric_step[5m]) == 0
for: 10m
annotations:
  summary: "Training has stalled"
  description: "No progress in training steps for 10 minutes"
```

## Mnemosyne-Specific Monitoring

For the Mnemosyne (Titans + SEDD) model, pay special attention to:

### Memory Bank Metrics
- `memory_bank_utilization`: Should increase as model learns
- `surprise_threshold`: Adaptive threshold for memory storage
- `memory_stores`: Rate of memory storage operations

### SEDD Loss Components
- `score_entropy_loss`: Primary SEDD objective
- `kl_divergence`: Should decrease over time
- Watch for balance between CE loss and entropy regularization

### Expected Experiments
Common experiment names you'll see:
- `mnemosyne-training`: Main production training
- `mnemosyne-ablation`: Ablation studies
- `mnemosyne-hpo`: Hyperparameter optimization
- `sedd-baseline`: Baseline SEDD without Titans
- `titans-baseline`: Baseline Titans without SEDD

## Conclusion

These dashboards provide comprehensive monitoring for MLOps workflows, enabling:
- Real-time training monitoring across all experiments
- Early problem detection
- Performance optimization
- Quality assurance
- Resource efficiency
- Multi-experiment comparison

The system now automatically tracks ALL active experiments without configuration, making it easy to monitor multiple training runs, ablation studies, and hyperparameter searches simultaneously.