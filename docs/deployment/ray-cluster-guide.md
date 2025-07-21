# Ray Cluster Guide

## Overview

Ray enables distributed training across multiple machines and GPUs, providing seamless cluster management, automatic GPU allocation, and fault-tolerant training.

## Current Deployment: Kubernetes with KubeRay

### Cluster Configuration
- **Platform**: KubeRay operator on k3s
- **Ray Version**: 2.47.1 (Python 3.11)
- **Namespace**: `ray-cluster`

### Architecture
- **Head Node**: 4 CPUs, 8Gi RAM, auto-scaling enabled
- **GPU Workers**: 0-1 auto-scaling workers with NVIDIA runtime
- **Dependencies**: PyTorch, Transformers, MLflow installed via init containers

### Access Points
- **Ray Client**: `ray://<gpu-host>:31010`
- **Ray Dashboard**: http://<gpu-host>:31011
- **Internal**: `ray://ray-head-service.ray-cluster.svc.cluster.local:10001`

## Deployment

### Deploy Ray Cluster
```bash
# Using Kustomize (recommended)
kubectl apply -k k8s/kustomize/base/raycluster

# Verify deployment
kubectl get raycluster sedd-ray-cluster -n ray-cluster
kubectl get pods -n ray-cluster

# Check dependency installation
kubectl logs sedd-ray-cluster-head -n ray-cluster -c install-deps
```

### Submit Jobs
```python
# Connect from Python
import ray
ray.init(address='ray://<gpu-host>:31010')

# Submit job via CLI
ray job submit --address http://<gpu-host>:31010 -- python train.py
```

### Monitor Cluster
```bash
# Access Ray dashboard
open http://<gpu-host>:31011

# Check cluster resources
ray job submit --address http://<gpu-host>:31010 -- python -c "
import ray
ray.init()
print('Resources:', ray.cluster_resources())
"
```

## Alternative: Manual Ray Cluster

### Hardware Setup
- **Head Node (Mac M2)**: 8 CPU cores, 16GB RAM
- **Worker Node (Linux)**: 16 CPU cores, 2 GPUs, 64GB RAM

### Installation
```bash
# Install Ray on all machines
pip install "ray[default,train,tune]==2.47.1"

# Start head node
ray start --head --node-ip-address=$(hostname -I | awk '{print $1}') --port=6379

# Join worker node
ray start --address=head-node-ip:6379 --num-gpus=2
```

## Training Configuration

### Ray Train Integration
```python
from ray import train
from ray.train.torch import TorchTrainer
from ray.train import ScalingConfig

trainer = TorchTrainer(
    train_loop_per_worker=train_func,
    scaling_config=ScalingConfig(
        num_workers=2,
        use_gpu=True,
        resources_per_worker={"GPU": 1}
    ),
    run_config=train.RunConfig(
        storage_path="s3://seaweedfs-s3.seaweedfs:8333/checkpoints",
        name="sedd-training",
        checkpoint_config=train.CheckpointConfig(
            num_to_keep=3,
            checkpoint_at_end=True,
        ),
    ),
)
```

### Storage Integration
- **SeaweedFS**: S3-compatible storage for checkpoints
- **MLflow**: Experiment tracking at http://<gpu-host>:30500
- **Aim**: Real-time metrics at http://<gpu-host>:30480

## Troubleshooting

### Common Issues
1. **Dependency Installation**: Check init container logs
2. **GPU Access**: Verify NVIDIA runtime with `kubectl describe pod`
3. **Port Conflicts**: Ensure NodePort services use unique ports
4. **Package Timeouts**: Use runtime dependency installation

### Cleanup
```bash
# Delete Ray cluster
kubectl delete raycluster sedd-ray-cluster -n ray-cluster

# Stop manual Ray cluster
ray stop
```
