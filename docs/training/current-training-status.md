# Current Training Status

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


## Active Configuration

### Model Architecture
- **Type**: Mnemosyne (Titans + SEDD integration)
- **Parameters**: ~44M
- **Configuration**:
  - d_model: 512
  - n_heads: 8
  - n_layers: 6
  - Memory layers: 3
  - Surprise threshold: 0.15

### Training Setup
- **Dataset**: Exercism v2.0 (26 programming languages)
- **Batch Size**: 64 (optimized)
- **Learning Rate**: 5e-4
- **Epochs**: 50
- **Hardware**: 2x GPUs (RTX 4070 Ti + RTX 3090)

## Training Scripts

### Production Training
```bash
# Run optimized production training
python scripts/train_titans.py --config configs/mnemosyne_balanced.yaml

# Monitor training
python scripts/monitor_training.py
```

### Hyperparameter Optimization
```bash
# Run HPO with Ray Tune
python scripts/train-local-hpo.py

# Search space includes:
# - d_model: [256, 384, 512]
# - n_heads: [4, 6, 8]
# - n_layers: [4, 6]
# - learning_rate: [1e-4, 5e-4]
```

## Monitoring Endpoints

### MLflow
- **URL**: http://<gpu-host>:30500
- **Purpose**: Experiment tracking, model registry
- **Credentials**: admin/admin (if prompted)

### Ray Dashboard
- **URL**: http://<gpu-host>:31011
- **Purpose**: Distributed training monitoring
- **Shows**: Worker status, GPU utilization, job progress

### Grafana
- **URL**: http://<gpu-host>:30301
- **Purpose**: System metrics, performance monitoring
- **Credentials**: admin/A3PkhGtMhEgu2bU

### Prometheus
- **URL**: http://<gpu-host>:30090
- **Purpose**: Metrics collection backend

## Expected Outcomes

### Performance Targets
- **Perplexity**: 25-75% reduction vs baseline
- **Speed**: 100+ tokens/sec (M2), 500+ tokens/sec (2xGPU)
- **MAUVE Score**: > 0.95 for conditional generation
- **Memory**: < 10% overhead vs standard diffusion

### Training Duration
- **HPO**: 2-4 hours for 12 trials
- **Full Training**: 4-6 hours for 50 epochs
- **Checkpointing**: Every 5 epochs

## Storage Locations

### Model Checkpoints
- **SeaweedFS**: `s3://seaweedfs-s3.seaweedfs:8333/checkpoints/`
- **Local Backup**: `checkpoints/`

### Training Artifacts
- **MLflow**: Metrics, parameters, model versions
- **Logs**: `logs/training/`

## Quick Commands

```bash
# Check training progress
kubectl logs sedd-ray-cluster-head -n ray-cluster

# View GPU utilization
nvidia-smi

# Submit new job
ray job submit --address http://<gpu-host>:31010 -- python train.py

# Stop training gracefully
ray job stop <job-id>
```