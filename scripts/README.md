# Scripts Directory

This directory contains scripts for managing the distributed diffusion model training setup.

## Current Architecture

- **Compute**: MicroK8s cluster on workstation with 2 GPUs (36GB VRAM)
- **Storage**: MinIO + Redis on NAS (44TB) via External Services
- **Training**: Ray distributed framework

## Active Scripts

### Setup (`setup/`)

- `deploy_storage_on_k8s.sh` - Deploy storage integration with K8s
- `setup_hybrid_cluster.sh` - Set up MicroK8s + NAS storage services
- `launch_training.sh` - Launch distributed training with monitoring
- `start_training.sh` - Simple training launcher
- `get_nas_ip.sh` - Utility to find NAS IP address

### Monitoring (`monitoring/`)

- `monitor.sh` - Simple cluster status monitor
- `check_gpu_ready.sh` - Check GPU operator status
- `check_ray_logs.sh` - View Ray cluster logs
- `watch_pods.sh` - Real-time pod monitoring

### Manifests (`manifests/`)

- `ray-with-storage.yaml` - Ray cluster with storage integration
- `nas-storage-services.yaml` - External services for NAS
- `gpu-test.yaml` - GPU allocation test pod

## Quick Start

```bash
# 1. Check GPU readiness
./scripts/monitoring/check_gpu_ready.sh

# 2. Deploy storage integration
./scripts/setup/deploy_storage_on_k8s.sh

# 3. Monitor cluster
./scripts/monitoring/monitor.sh

# 4. Launch training
./scripts/setup/launch_training.sh
```

## Access Points

- Ray Dashboard: http://<gpu-host>:30265
- MinIO Console: http://<nas-host>:9001
- Kubeconfig: `export KUBECONFIG=~/.kube/microk8s-config`

## Obsolete Scripts

Scripts in `obsolete/` are kept for reference but are no longer used:
- K3s attempts (using MicroK8s instead)
- Docker Swarm setup (using K8s External Services instead)
- Old deployment scripts (superseded by current approach)
