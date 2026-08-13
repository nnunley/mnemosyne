# Mnemosyne Deployment and Training Guide

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


## Overview

This guide covers the complete deployment and training pipeline for Mnemosyne, our state-of-the-art diffusion language model combining SEDD, Mercury, Mnemosyne memory, and neurosymbolic reasoning.

## Architecture Summary

Mnemosyne integrates four key innovations:
1. **Discrete Diffusion** (SEDD) - Score entropy loss for GPT-2 level quality
2. **Parallel Generation** (Mercury) - 1000+ tokens/sec generation speed
3. **Long-Term Memory** (Titans) - Persistent memory across sequences
4. **Efficiency & Reasoning** - MLA compression, MoE routing, neurosymbolic reasoning

## Deployment Status

✅ **Completed Components:**
- Ray cluster deployed on Kubernetes (MicroK8s)
- KubeRay operator for autoscaling
- SeaweedFS for distributed storage (1.3TB available)
- Monitoring stack (MLflow, Aim, Prometheus, Grafana)
- Training data pipeline with Ray Datasets
- Tree-sitter grammars for code masking

## Quick Start

### 1. Connect to Kubernetes Cluster

```bash
export KUBECONFIG=~/.kube/config-microk8s
kubectl get nodes
```

### 2. Access Services

- **Ray Dashboard**: http://<gpu-host>:30268
- **MLflow**: http://<gpu-host>:30500
- **Aim**: http://<gpu-host>:30480
- **Grafana**: http://<gpu-host>:30301
- **Prometheus**: http://<gpu-host>:30090

### 3. Download Training Data

```bash
# Apply the data initialization job
kubectl apply -f k8s/ray-data-init-job.yaml

# Monitor download progress
kubectl logs -f job/mnemosyne-data-download -n ray-cluster
```

This downloads:
- FineWeb-Edu (10B tokens) - Educational content
- The Stack v2 (Python) - Code examples
- OpenWebMath - Mathematical content
- Wikipedia - General knowledge
- StarCoder - Additional code data
- ArXiv - Scientific papers

### 4. Setup Tree-Sitter for Code Masking

```bash
# Install grammars for all programming languages
python scripts/setup-tree-sitter-grammars.py
```

Supports: Python, JavaScript, TypeScript, Java, C/C++, Go, Rust, Ruby, PHP, and more.

### 5. Create Monitoring Dashboard

```bash
# Setup Grafana dashboards
python scripts/create-training-dashboard.py --setup-rules
```

### 6. Start Training

#### Option A: Distributed Training with Ray Datasets

```bash
# Train with real data from SeaweedFS
python scripts/train-mnemosyne-ray-data.py \
  --config full \
  --num-workers 4 \
  --batch-size 32 \
  --datasets fineweb-edu the-stack-v2-python wikipedia \
  --ray-address ray://<gpu-host>:30004
```

#### Option B: Hyperparameter Optimization

```bash
# Run HPO with Ray Tune
python scripts/train-mnemosyne-ray-hpo.py \
  --experiment full_hpo \
  --num-samples 50 \
  --ray-address ray://<gpu-host>:30004
```

#### Option C: Quick Test with Dummy Data

```bash
# Test setup with dummy data
python scripts/train-mnemosyne-distributed.py \
  --config efficiency \
  --steps 100 \
  --ray-address ray://<gpu-host>:30004
```

## Model Configurations

### Full Configuration
- All features enabled: SEDD + Mercury + Titans + MLA + MoE + Neurosymbolic
- Best quality but highest resource usage
- Recommended for final training

### Efficiency Configuration
- Focus on MLA and MoE optimizations
- 93.3% KV cache compression
- Good balance of quality and speed

### Neurosymbolic Configuration
- Emphasis on reasoning capabilities
- Chain-of-thought generation
- Best for complex reasoning tasks

## Training Data Organization

Data is stored in SeaweedFS at:
- Bucket: `mnemosyne-data`
- Format: Parquet files
- Access: S3-compatible API

### Available Datasets

| Dataset | Size | Content | Use Case |
|---------|------|---------|----------|
| fineweb-edu | 10B tokens | Educational | General knowledge |
| the-stack-v2-python | 1M examples | Python code | Code generation |
| open-web-math | 100k docs | Mathematical | Math reasoning |
| wikipedia | 1M articles | Encyclopedia | Factual knowledge |
| starcoder-python | 500k examples | Python code | Additional code |
| arxiv | 100k abstracts | Scientific | Technical content |

## Monitoring Training

### Real-time Metrics

1. **Grafana Dashboard**
   - Training loss and perplexity
   - Ray cluster CPU/memory usage
   - GPU utilization
   - Data loading throughput
   - MoE load balancing
   - Memory utilization
   - Reasoning steps

2. **MLflow Tracking**
   - Hyperparameters
   - Model checkpoints
   - Training curves
   - Experiment comparison

3. **Aim Tracking**
   - Real-time loss visualization
   - System metrics
   - Distributed training coordination

### Alerts

Prometheus alerts configured for:
- High training loss (>10 for 5 min)
- Training stalled (<0.1 steps/sec)
- High memory usage (>90%)
- Worker node failures

## Troubleshooting

### Ray Cluster Issues

```bash
# Check cluster status
kubectl get raycluster -n ray-cluster
kubectl get pods -n ray-cluster

# View head node logs
kubectl logs -n ray-cluster -l ray.io/node-type=head

# Test connection
python test-ray-connection.py
```

### Storage Issues

```bash
# Check SeaweedFS status
kubectl get pods -n seaweedfs

# Test S3 access
python test-s3.py

# Check available space
kubectl exec -n seaweedfs seaweedfs-master-0 -- weed shell -c "fs.du /"
```

### Training Issues

```bash
# Check worker logs
kubectl logs -n ray-cluster -l ray.io/node-type=worker

# Monitor resource usage
kubectl top nodes
kubectl top pods -n ray-cluster

# Check MLflow logs
kubectl logs -n mlflow deployment/mlflow-server
```

## Scaling

### Add More Workers

```bash
# Scale Ray workers
kubectl scale deployment ray-worker -n ray-cluster --replicas=6

# Or edit the RayCluster resource for autoscaling
kubectl edit raycluster mnemosyne-cluster -n ray-cluster
```

### GPU Workers

If GPUs become available:
```yaml
# Add to worker group spec
resources:
  limits:
    nvidia.com/gpu: 1
```

## Best Practices

1. **Data Loading**
   - Use Ray Datasets for distributed loading
   - Enable local shuffle for better randomization
   - Adjust batch size based on memory

2. **Checkpointing**
   - Save checkpoints every 1000 steps
   - Use SeaweedFS for distributed access
   - Keep last 3 checkpoints

3. **Monitoring**
   - Watch Grafana dashboards during training
   - Set up alerts for critical metrics
   - Log custom metrics for debugging

4. **Code Masking**
   - Use tree-sitter for syntax-aware masking
   - Maintain 15% mask ratio for code
   - Vary masking strategies by language

## Next Steps

1. **Production Training**
   - Scale to full datasets
   - Enable mixed precision training
   - Implement gradient accumulation

2. **Model Evaluation**
   - Run perplexity benchmarks
   - Test generation quality
   - Measure inference speed

3. **Deployment**
   - Export optimized model
   - Setup Ray Serve for inference
   - Create API endpoints

## Support

- Issues: Check logs and dashboards first
- Ray Dashboard: http://<gpu-host>:30268
- MLflow UI: http://<gpu-host>:30500
- Cluster admin: kubectl commands with KUBECONFIG set