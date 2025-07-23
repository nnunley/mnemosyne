# Clean End-to-End Training Deployment Options

This document outlines different deployment approaches for the clean end-to-end training pipeline with percentage-based perplexity monitoring.

## 🚀 Features

- **Clean Start**: No checkpoint loading, fresh model initialization
- **Percentage-Based Early Exit**: Exits when perplexity increases by configurable percentage (default: 15%)
- **Stage Progression**: 10 stages from synthetic data to safety measures
- **MLflow Integration**: Comprehensive metrics logging
- **Ray Distributed Training**: Multi-GPU support
- **Memory Safety**: Automated cleanup and resource management

## 📁 Deployment Options

### Option 1: Direct Kubernetes (Recommended)

**File**: `k8s/clean-end-to-end-optimized.yaml`

**Advantages**:
- Simple deployment
- No code duplication
- Direct script mounting from host
- Easy to maintain

**Usage**:
```bash
kubectl apply -f k8s/clean-end-to-end-optimized.yaml
```

**Monitoring**:
```bash
# Check job status
kubectl get jobs -n ray-cluster

# View logs
kubectl logs -n ray-cluster job/clean-end-to-end-stages-1-10 -f

# Check MLflow dashboard
open http://<gpu-host>:30500
```

### Option 2: Helm Chart with Jinja2 Templating

**Directory**: `helm/clean-training/`

**Advantages**:
- Full configuration management
- Environment-specific values
- Templated deployments
- Professional deployment strategy
- Easy parameter tuning

**Usage**:
```bash
# Install with default values
helm install clean-training ./helm/clean-training -n ray-cluster

# Install with custom perplexity threshold
helm install clean-training ./helm/clean-training -n ray-cluster \
  --set training.perplexityMonitoring.thresholdPercent=20.0 \
  --set training.batchSize=16

# Upgrade deployment
helm upgrade clean-training ./helm/clean-training -n ray-cluster \
  --set training.model.hiddenSize=1024

# View status
helm status clean-training -n ray-cluster

# Uninstall
helm uninstall clean-training -n ray-cluster
```

**Configuration Examples**:

```yaml
# Custom values for development
training:
  perplexityMonitoring:
    thresholdPercent: 10.0  # More sensitive
    patience: 3
  batchSize: 4  # Smaller for dev
  batchesPerStage: 100  # Faster iteration
```

```yaml
# Custom values for production
training:
  perplexityMonitoring:
    thresholdPercent: 20.0  # Less sensitive
    patience: 7
  batchSize: 16  # Larger batches
  batchesPerStage: 1000  # More thorough training
  model:
    hiddenSize: 1024  # Larger model
    numLayers: 24
```

## 🔧 Configuration Parameters

### Perplexity Monitoring
- `perplexityMonitoring.thresholdPercent`: Percentage increase to trigger exit (default: 15%)
- `perplexityMonitoring.patience`: Consecutive increases needed (default: 5)
- `perplexityMonitoring.windowSize`: Batches to monitor (default: 10)

### Model Architecture
- `model.hiddenSize`: Hidden dimension (default: 768)
- `model.numLayers`: Number of layers (default: 12)
- `model.vocabSize`: Vocabulary size (default: 50257)

### Training Parameters
- `training.batchSize`: Batch size (default: 8)
- `training.batchesPerStage`: Batches per stage (default: 500)
- `training.learningRate`: Learning rate (default: 5e-4)

## 📊 Monitoring and Results

### MLflow Dashboard
Access training metrics at: http://<gpu-host>:30500

**Key Metrics**:
- `stage_N_perplexity`: Current perplexity per stage
- `stage_N_baseline_perplexity`: Baseline for comparison
- `stage_N_percent_increase`: Percentage increase from baseline
- `stage_N_consecutive_increases`: Early exit monitoring
- `stage_N_early_exit`: Flag when early exit occurs

### Log Analysis
```bash
# Real-time monitoring
kubectl logs -n ray-cluster job/clean-end-to-end-stages-1-10 -f

# Search for early exits
kubectl logs -n ray-cluster job/clean-end-to-end-stages-1-10 | grep "Early exit"

# Check perplexity trends
kubectl logs -n ray-cluster job/clean-end-to-end-stages-1-10 | grep "Baseline perplexity"
```

## 🛠️ Customization Examples

### Experiment with Different Thresholds
```bash
# Very sensitive (5% threshold)
helm install sensitive-training ./helm/clean-training -n ray-cluster \
  --set training.perplexityMonitoring.thresholdPercent=5.0

# Very conservative (25% threshold)  
helm install conservative-training ./helm/clean-training -n ray-cluster \
  --set training.perplexityMonitoring.thresholdPercent=25.0
```

### Different Model Sizes
```bash
# Large model
helm install large-model ./helm/clean-training -n ray-cluster \
  --set training.model.hiddenSize=1024 \
  --set training.model.numLayers=24 \
  --set training.batchSize=4  # Reduce batch size for memory

# Small model (faster training)
helm install small-model ./helm/clean-training -n ray-cluster \
  --set training.model.hiddenSize=512 \
  --set training.model.numLayers=8 \
  --set training.batchSize=16  # Increase batch size
```

## 🏆 Best Practices

1. **Start with Default Settings**: Use 15% threshold for initial experiments
2. **Monitor MLflow**: Watch for early exit patterns across stages
3. **Adjust Based on Results**: Tune threshold based on training behavior
4. **Use Helm for Production**: Better configuration management and repeatability
5. **Resource Monitoring**: Check GPU memory usage and adjust batch sizes accordingly

## 🔍 Troubleshooting

### Early Exit Too Frequent
- Increase `thresholdPercent` (try 20-25%)
- Increase `patience` (try 7-10)
- Check if data quality issues

### No Early Exit When Expected
- Decrease `thresholdPercent` (try 10-12%)
- Decrease `patience` (try 3-4)
- Check baseline establishment logic

### Memory Issues
- Reduce `batchSize`
- Enable gradient checkpointing
- Reduce model size parameters

### Slow Training
- Increase `batchSize` if memory allows
- Use multiple GPUs
- Reduce `batchesPerStage` for faster iteration

## 📝 Files Overview

```
k8s/
├── clean-end-to-end-optimized.yaml     # Direct Kubernetes deployment
└── clean-end-to-end-stages-1-10.yaml   # Legacy with ConfigMap (deprecated)

helm/clean-training/
├── Chart.yaml                          # Helm chart metadata
├── values.yaml                         # Default configuration
└── templates/
    ├── _helpers.tpl                    # Template helpers
    ├── job.yaml                        # Main job template  
    └── service.yaml                    # Optional service

scripts/
└── train_clean_end_to_end_stages_1_10.py  # Main training script
```

Choose the deployment method that best fits your workflow and requirements!