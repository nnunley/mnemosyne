# Monitoring Guide

## Overview

Comprehensive monitoring stack for SEDD/Mnemosyne training, covering experiment tracking, system metrics, and distributed training visualization.

## Monitoring Stack

### 1. MLflow (Experiment Tracking)
- **URL**: http://<gpu-host>:30500
- **Purpose**: Experiment tracking, model registry, artifact storage
- **Features**:
  - Hyperparameter tracking
  - Metric visualization
  - Model versioning
  - Integration with SeaweedFS for artifacts

### 2. Grafana (System Monitoring)
- **URL**: http://<gpu-host>:30301
- **Credentials**: admin/admin (or admin/A3PkhGtMhEgu2bU if changed)
- **Purpose**: Real-time system and training metrics
- **Dashboards**:
  - **MLOps Training Dashboard** (Comprehensive): mlops-training
  - Ray cluster performance
  - GPU utilization
  - Training progress
  - System resources

### 3. Prometheus (Metrics Backend)
- **URL**: http://<gpu-host>:30090
- **Purpose**: Time-series metric collection
- **Targets**:
  - Ray cluster metrics (port 8080)
  - Node metrics
  - Custom training metrics

### 4. Ray Dashboard (Distributed Training)
- **URL**: http://<gpu-host>:31011
- **Purpose**: Ray cluster monitoring
- **Features**:
  - Worker status
  - Job progress
  - Resource utilization
  - Task distribution

### 5. Aim (Alternative Tracking)
- **URL**: http://<gpu-host>:30480
- **Status**: Optional (if PVC issues resolved)
- **Features**: Real-time experiment visualization

### 6. Weights & Biases (Cloud Option)
- **Setup**: Configure with API key
- **Features**: Collaborative tracking, reports

## Integration with Training

### MLflow Integration
```python
import mlflow
from mlflow.tracking import MlflowClient

# Set tracking URI
mlflow.set_tracking_uri("http://<gpu-host>:30500")

# Start run
with mlflow.start_run(experiment_name="mnemosyne-training"):
    mlflow.log_params({
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 6,
        "batch_size": 64
    })
    
    # Log metrics during training
    mlflow.log_metric("loss", loss.item(), step=step)
    mlflow.log_metric("perplexity", perplexity, step=step)
```

### TensorBoard (Local)
```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('logs/train')
writer.add_scalar('Loss/train', loss, step)
writer.add_histogram('gradients', grad, step)
```

### Custom Metrics to Track

#### Training Metrics
- Loss (score entropy, NLL)
- Perplexity
- Learning rate
- Gradient norm
- Memory bank utilization

#### Performance Metrics
- Tokens per second
- GPU memory usage
- Batch processing time
- Checkpoint save time

#### Model Quality
- Validation perplexity
- MAUVE score
- Generation quality samples
- Infilling accuracy

## Monitoring Workflows

### During Training
1. **Real-time Monitoring**:
   - Watch Grafana for system health
   - Check Ray dashboard for job progress
   - Monitor MLflow for loss curves

2. **Experiment Comparison**:
   - Use MLflow UI to compare runs
   - Track hyperparameter impact
   - Identify best configurations

3. **Resource Optimization**:
   - Monitor GPU utilization in Grafana
   - Check memory usage patterns
   - Optimize batch sizes based on metrics

### Post-Training Analysis
1. **Model Selection**:
   - Compare validation metrics in MLflow
   - Review training curves
   - Select best checkpoint

2. **Performance Analysis**:
   - Export Grafana dashboards
   - Analyze resource utilization
   - Generate training reports

## Alerts and Notifications

### Grafana Alerts
- GPU memory > 90%
- Training loss not decreasing
- Worker node failures
- Storage capacity warnings

### MLflow Notifications
- Training completed
- Best model improved
- Experiment failures

## Deploying the MLOps Dashboard

### Comprehensive MLOps Monitoring
The MLOps Training Dashboard provides all essential metrics for LLMOps in one place:

```bash
# Deploy the comprehensive MLOps dashboard
./scripts/deploy-mlops-dashboard.sh
```

This dashboard includes:
- **Training Overview**: Epochs, progress %, perplexity, learning rate
- **Loss Metrics**: Training/validation loss, score entropy, KL divergence
- **Compute Resources**: GPU utilization, memory usage, throughput
- **Training Performance**: Tokens/sec, batch times, memory bank usage
- **Model Quality**: MAUVE score, BLEU score, generation diversity
- **System Health**: Ray cluster status, gradient statistics, checkpointing

## Quick Commands

```bash
# Access monitoring UIs
open http://<gpu-host>:30500  # MLflow
open http://<gpu-host>:30301  # Grafana
open http://<gpu-host>:31011  # Ray Dashboard

# Deploy MLOps dashboard
./scripts/deploy-mlops-dashboard.sh

# Check metrics via CLI
mlflow experiments list --tracking-uri http://<gpu-host>:30500
ray status --address ray://<gpu-host>:31010

# Export metrics
python scripts/export_metrics.py --experiment mnemosyne-training
```