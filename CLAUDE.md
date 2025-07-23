# Diffusion Model Project

## Important Environment Settings

```bash
# Always use this for kubectl commands
export KUBECONFIG=~/.kube/k3s-workstation-config

# Or set directly in commands:
kubectl --kubeconfig=~/.kube/k3s-workstation-config get nodes
```

## Kubernetes Cluster Access

- **Cluster**: k3s on Linux workstation (<gpu-host>)
- **Config File**: `~/.kube/k3s-workstation-config`
- **Node Name**: `ndn-master` (Ready, control-plane/master)
- **GPUs**: 2x NVIDIA GPUs (RTX 4070 Ti + RTX 3090)
- **Available Namespaces**:
  - `ray-cluster` - For Ray distributed training
  - `mlflow` - MLflow tracking server
  - `aim-tracking` - Aim experiment tracking
  - `seaweedfs` - S3-compatible storage
  - `monitoring` - Prometheus/Grafana
  - `builds` - Kaniko build system
  - `kuberay-system` - KubeRay operator

## Project Overview

This project implements a state-of-the-art diffusion-based language model combining:
- **Mercury**: Ultra-fast parallel token generation (1000+ tokens/sec)
- **SEDD**: Score entropy loss for GPT-2 level quality
- **Ray**: Distributed training across Mac M2 + Linux GPU workstation

Expected outcome: 25-75% perplexity reduction with 100-500+ tokens/sec generation speed.

## Training Best Practices

- Make sure that any training script we generate always includes mlflow metrics for LLM evaluation (perplexity, bleu, etc)
- Make sure to add ray tags to indicate when we're using synthetic training data, and/or the datasets that are in use in the current training job