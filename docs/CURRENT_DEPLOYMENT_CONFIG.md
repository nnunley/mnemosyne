# Current Deployment Configuration - ByteDance PMA Titans Training

## Active Deployment Status

**Date**: January 24, 2025
**Deployment**: `hybrid-titans-pma-nw5d8`
**Status**: ContainerCreating (30+ minutes)
**Issue**: Extremely slow PyTorch image pull

## Current Configuration

### Pod Specification
```yaml
# k8s/hybrid-titans-pma-job.yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: hybrid-titans-config
  namespace: ray-cluster
data:
  hybrid_titans_compact.py: |
    # 487 lines of embedded training code
    # Implements ByteDance PMA + Titans Memory model
---
apiVersion: batch/v1
kind: Job
metadata:
  name: hybrid-titans-pma
  namespace: ray-cluster
spec:
  template:
    spec:
      restartPolicy: Never
      nodeSelector:
        kubernetes.io/hostname: ndn-master
      containers:
      - name: hybrid-titans
        image: nvcr.io/nvidia/pytorch:23.10-py3
        command: ["bash", "-c"]
        args:
        - |
          pip install mlflow==2.8.0
          cp /config/hybrid_titans_compact.py /tmp/
          python /tmp/hybrid_titans_compact.py
        volumeMounts:
        - name: config
          mountPath: /config
        resources:
          requests:
            nvidia.com/gpu: 1
            memory: "8Gi"
            cpu: "2"
          limits:
            nvidia.com/gpu: 1
            memory: "16Gi"
            cpu: "4"
        env:
        - name: CUDA_VISIBLE_DEVICES
          value: "1"  # Use RTX 3090
        - name: MLFLOW_TRACKING_URI
          value: "http://<gpu-host>:30500"
      volumes:
      - name: config
        configMap:
          name: hybrid-titans-config
```

### Model Configuration
```python
config = TitansConfig(
    hidden_size=576,  # Reduced for GPU memory
    num_layers=9,
    memory_size=6000,
    batch_size=4,
    learning_rate=1e-4,
    total_tokens=int(3e9),  # 3B tokens
    pma_enabled=True,
    pma_method='sma',
    pma_start_fraction=0.3,
    pma_merge_fraction=0.8
)
```

### ByteDance PMA Configuration
```python
pma_config = PMAConfig(
    model_size=model_size,
    total_tokens=config.total_tokens,
    num_checkpoints_to_merge=8,
    averaging_method=config.pma_method,
    start_fraction=config.pma_start_fraction,
    merge_fraction=config.pma_merge_fraction
)
```

## Cluster Resources

### Node Status
```
NAME         STATUS   ROLES                  AGE   VERSION
ndn-master   Ready    control-plane,master   10d   v1.32.6+k3s1
```

### Resource Allocation
```
Allocated resources:
  cpu                15900m (99%)   # Freed up by deleting Ray deps pods
  memory             47092Mi (36%)
  nvidia.com/gpu     1              # RTX 3090 available on CUDA_VISIBLE_DEVICES=1
```

### Active Pods in ray-cluster namespace
```
NAME                                           READY   STATUS
hybrid-titans-pma-nw5d8                       0/1     ContainerCreating  # Our deployment
sedd-ray-cluster-head-7s9qz                   2/2     Running           # 4 CPU, 4Gi RAM
sedd-ray-cluster-worker-gpu-workers-gmzrz     1/1     Running           # 4 CPU, 4Gi RAM, 1 GPU
redis-76d95f76f6-8qkpr                         1/1     Running           # 1 CPU, 2Gi RAM
ml-dependencies-mrlbw                          1/1     Running           # 500m CPU, 1Gi RAM
```

## Infrastructure Details

### Kubernetes Cluster
- **Type**: k3s single-node cluster
- **Host**: <gpu-host> (Linux workstation)
- **Node**: ndn-master (control-plane/master)
- **Resources**: 16 CPU cores, 131GB RAM, 2x NVIDIA GPUs

### GPU Configuration
- **GPU 0**: RTX 4070 Ti (12GB) - Used by existing Ray worker
- **GPU 1**: RTX 3090 (24GB) - Available for our training job
- **Runtime**: nvidia-docker configured
- **CUDA**: Available in PyTorch image

### MLflow Tracking
- **URL**: http://<gpu-host>:30500
- **Experiment**: "hybrid-titans-pma"
- **Status**: Ready to receive metrics

## Current Issue Analysis

### Image Pull Performance
```
Event Timeline:
17m ago: Normal    Scheduled     Successfully assigned to ndn-master
16m ago: Normal    Pulling       Pulling image "nvcr.io/nvidia/pytorch:23.10-py3"
Now:     Status    ContainerCreating (30+ minutes total)
```

### Root Cause
- **Image Size**: `nvcr.io/nvidia/pytorch:23.10-py3` is 6-8GB
- **Network Issues**: Possible slow download from NVIDIA registry
- **Previous Events**: "NodeNotReady" warnings 8-9 minutes ago may have interrupted pull
- **Comparison**: Other PyTorch pulls typically complete in 5-15 minutes

### Alternative Images Used
- ✅ `rayproject/ray:2.47.1-py311-gpu` - Already cached, faster
- ❌ `nvcr.io/nvidia/pytorch:23.10-py3` - Currently pulling slowly
- ✅ `pytorch/pytorch:2.3.1-cuda11.8-cudnn8-runtime` - Available alternative

## Training Pipeline Expected Flow

### 1. Initialization Phase
```python
# Model creation: ~30M parameters (576 hidden, 9 layers)
total_params = sum(p.numel() for p in self.model.parameters())
logger.info(f"Titans model: {total_params:,} parameters")

# PMA handler setup
pma_handler = PMAHandler(pma_config)
logger.info(f"PMA: interval={checkpoint_interval} steps, method={method}")
```

### 2. Training Phase (30% - 80% of training)
```python
# Regular training with checkpoint saving
if pma_handler.should_save_checkpoint(step, total_steps):
    pma_handler.save_checkpoint(model, optimizer, step, metrics)

# Memory operations
surprise_scores = self.compute_surprise(x)
self.store_memories(x, surprise_scores)
retrieved_memories = self.retrieve_memories(x)
```

### 3. PMA Merge Phase (80% of training)
```python
if pma_handler.should_perform_merge(step, total_steps):
    logger.info("🎯 Performing ByteDance PMA merge")

    original_eval = self.evaluate()
    averaged_model = pma_handler.perform_merge(self.model)
    self.model = averaged_model.to(self.device)
    averaged_eval = self.evaluate()

    mlflow.log_metrics({
        'pma_original_loss': original_eval['eval_loss'],
        'pma_averaged_loss': averaged_eval['eval_loss'],
        'pma_improvement': original_eval['eval_loss'] - averaged_eval['eval_loss']
    }, step=step)
```

### 4. Expected MLflow Metrics
- **Training**: loss, perplexity, learning_rate
- **Memory**: surprise_score, memory_utilization, avg_importance
- **PMA**: pma_original_loss, pma_averaged_loss, pma_improvement, pma_merge_step

## Next Steps

### Immediate (Waiting for Container)
1. Monitor pod until image pull completes
2. Watch logs for successful training initialization
3. Verify MLflow metrics appear at http://<gpu-host>:30500

### Validation Tasks
1. **Model Initialization**: Verify ~30M parameter model loads correctly
2. **GPU Utilization**: Confirm RTX 3090 (CUDA:1) is being used
3. **Memory Bank**: Check memory utilization > 0% (previous issue)
4. **PMA Checkpoints**: Verify checkpoints saved every interval
5. **PMA Merge**: Confirm merge happens at 80% training completion
6. **Performance**: Compare pre/post PMA merge metrics

### Performance Monitoring
```bash
# Check pod logs
kubectl logs hybrid-titans-pma-nw5d8 -n ray-cluster -f

# Monitor MLflow
open http://<gpu-host>:30500

# Check GPU utilization
kubectl exec -it hybrid-titans-pma-nw5d8 -n ray-cluster -- nvidia-smi
```

## Configuration Rationale

### Why This Specific Setup

**Image Choice**: `nvcr.io/nvidia/pytorch:23.10-py3`
- Latest PyTorch with CUDA optimization
- Pre-built mixed precision support
- Official NVIDIA container with performance tuning

**Resource Allocation**: 8Gi/16Gi memory, 2/4 CPU
- Reduced from previous 12Gi requests due to cluster constraints
- Sufficient for 30M parameter model with mixed precision
- GPU memory primary constraint (RTX 3090: 24GB)

**ConfigMap Strategy**: 487-line embedded script
- Single-file deployment
- No external code dependencies
- Easy to modify for experiments
- Complete training logic included

**PMA Configuration**: Start 30%, merge 80%
- Follows ByteDance paper recommendations
- Sufficient checkpoints collected (8 total)
- Merge late enough for stable training
- Simple Moving Average (SMA) for robustness

This configuration represents the convergence of our ByteDance PMA implementation with practical cluster resource constraints, optimized for research validation rather than production performance.
