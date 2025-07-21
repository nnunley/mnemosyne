# Multi-GPU SmolLM3 Stage 1 Training Deployment Guide

## Overview
This guide walks through deploying SmolLM3 Stage 1 training using both GPUs (RTX 4070 Ti + RTX 3090) on the Linux workstation.

## Prerequisites
- Kubernetes cluster running on <gpu-host> (<gpu-host>)
- Both GPUs available and NVIDIA runtime configured
- Access to fast storage at `/fast`
- Ray operator installed in the cluster

## Step 1: Sync Code to Linux Workstation

From your Mac:
```bash
# Option 1: Use the sync script
./sync_to_workstation.sh

# Option 2: Manual rsync
rsync -avz ./ <user>@<gpu-host>:/home/ndn/development/diffusion_model/

# Option 3: Git push/pull (if Gitea is accessible)
git push origin main
# Then on Linux workstation: git pull
```

## Step 2: Deploy Dataset Caching (First Time Only)

SSH to the Linux workstation:
```bash
ssh <user>@<gpu-host>
cd /home/ndn/development/diffusion_model
export KUBECONFIG=~/.kube/config  # or your k3s config

# Deploy the dataset caching job
kubectl apply -f k8s/smollm3-dataset-cache-job.yaml

# Monitor the caching progress
kubectl logs -n ray-cluster -f $(kubectl get pods -n ray-cluster -l app=dataset-cache -o jsonpath='{.items[0].metadata.name}')

# Wait for completion (should show "Dataset caching complete!")
kubectl wait --for=condition=complete --timeout=30m job/smollm3-dataset-cache -n ray-cluster
```

## Step 3: Deploy Multi-GPU Training

```bash
# Run the deployment script
./scripts/deploy-multi-gpu-training.sh

# Or manually:
# 1. Deploy Ray cluster with 2 GPU workers
kubectl apply -f k8s/raycluster-scaled.yaml

# 2. Wait for Ray cluster to be ready
kubectl wait --for=condition=ready pod -n ray-cluster -l ray.io/node-type=head

# 3. Deploy multi-GPU training job
kubectl apply -f k8s/smollm3-stage1-multi-gpu.yaml
```

## Step 4: Monitor Training Progress

### Check Pod Status
```bash
# Get training pod name
kubectl get pods -n ray-cluster -l app=smollm3-training

# Follow training logs
kubectl logs -n ray-cluster -f $(kubectl get pods -n ray-cluster -l job-name=smollm3-stage1-multi-gpu -o jsonpath='{.items[0].metadata.name}')
```

### Monitor GPU Usage
```bash
# GPU usage on worker 1
kubectl exec -n ray-cluster $(kubectl get pods -n ray-cluster -l ray.io/node-type=worker -o jsonpath='{.items[0].metadata.name}') -- nvidia-smi

# GPU usage on worker 2  
kubectl exec -n ray-cluster $(kubectl get pods -n ray-cluster -l ray.io/node-type=worker -o jsonpath='{.items[1].metadata.name}') -- nvidia-smi

# Continuous monitoring (watch mode)
watch -n 2 "kubectl exec -n ray-cluster \$(kubectl get pods -n ray-cluster -l ray.io/node-type=worker -o jsonpath='{.items[0].metadata.name}') -- nvidia-smi"
```

### Web Interfaces
- **Ray Dashboard**: http://<gpu-host>:31266
  - Monitor Ray cluster health
  - View job submissions
  - Check resource utilization

- **MLflow UI**: http://<gpu-host>:30500
  - Track training metrics
  - View loss curves
  - Compare experiments

- **Grafana**: http://<gpu-host>:30301
  - System-wide monitoring
  - GPU metrics over time
  - Resource utilization

## Step 5: Verify Multi-GPU Training

Look for these indicators in the logs:
```
[Rank 0] Using device: cuda:0
[Rank 0] GPU: NVIDIA GeForce RTX 4070 Ti
[Rank 1] Using device: cuda:1
[Rank 1] GPU: NVIDIA GeForce RTX 3090
[Rank 0] Creating SmolLM3-SEDD model...
[Rank 1] Creating SmolLM3-SEDD model...
```

## Troubleshooting

### Dataset Cache Issues
```bash
# Check if cache exists
kubectl exec -n ray-cluster deployment/mlflow-server -- ls -la /fast/dataset-cache/smollm3-stage1/

# Delete and recreate cache job if needed
kubectl delete job smollm3-dataset-cache -n ray-cluster
kubectl apply -f k8s/smollm3-dataset-cache-job.yaml
```

### Ray Cluster Issues
```bash
# Check Ray cluster status
kubectl get raycluster -n ray-cluster

# Check Ray worker pods
kubectl get pods -n ray-cluster -l ray.io/node-type=worker

# Restart Ray cluster if needed
kubectl delete raycluster sedd-ray-training-scaled -n ray-cluster
kubectl apply -f k8s/raycluster-scaled.yaml
```

### GPU Issues
```bash
# Check NVIDIA runtime
kubectl get nodes -o yaml | grep nvidia

# Check GPU availability
kubectl describe nodes | grep -A 5 "nvidia.com/gpu"

# Test GPU access
kubectl run gpu-test --rm -it --image=nvidia/cuda:11.8.0-base-ubuntu22.04 --restart=Never -- nvidia-smi
```

## Expected Performance

With both GPUs:
- **Effective Batch Size**: 64 (8 per GPU × 2 GPUs × 4 gradient accumulation)
- **Training Speed**: ~2x faster than single GPU
- **Memory Usage**: ~12-16GB per GPU
- **Token Processing**: ~8-10K tokens/second

## Monitoring Metrics

Key metrics to watch in MLflow:
- `train_loss`: Should decrease steadily
- `perplexity`: Target < 50 for good performance
- `learning_rate`: Follows cosine schedule
- `gpu_memory_used`: Should be < 20GB per GPU
- `ce_loss` and `entropy_loss`: Components of SEDD loss

## Stopping Training

```bash
# Delete the training job
kubectl delete job smollm3-stage1-multi-gpu -n ray-cluster

# Keep Ray cluster running for next training
# Or delete it to free resources:
kubectl delete raycluster sedd-ray-training-scaled -n ray-cluster
```

## Next Steps

After successful training:
1. Check final model in `/fast/models/smollm3-stage1/final/`
2. Download checkpoints from MLflow
3. Run inference tests with the trained model
4. Consider Stage 2 training with higher quality data