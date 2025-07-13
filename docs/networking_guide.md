# Titans Home Lab Networking Guide

## Overview

This guide helps you seamlessly work with your home lab whether you're connected locally or remotely via Tailscale. The Titans implementation automatically detects and uses the best available network paths.

## Quick Setup

### 1. Before Activating Tailscale

```bash
# Test current local connectivity
python scripts/setup_networking.py

# This will show you what's currently reachable
```

### 2. After Activating Tailscale

```bash
# Tailscale will create new IPs (100.x.x.x range)
sudo tailscale up

# Re-run setup to discover Tailscale endpoints
python scripts/setup_networking.py

# The system will now prefer Tailscale connections
```

### 3. Using Titans

```python
# This automatically uses the best available connection
from src.config.mnemosyne_config_networked import create_titans_config

config = create_titans_config("balanced")
# Ray, MLflow, storage all auto-configured!
```

## How It Works

### Network Discovery Priority

1. **Tailscale hostname** (e.g., `as6604t-b9cb.tail12345.ts.net`)
2. **Local hostname** (e.g., `as6604t-b9cb.local`)
3. **Tailscale IP** (e.g., `100.64.0.1`)
4. **Local IP** (e.g., `<gpu-host>`)

### Service Mapping

| Service | Local | Tailscale |
|---------|-------|-----------|
| Ray Head | `<gpu-host>:6379` | `100.x.x.x:6379` |
| MLflow | `<gpu-host>:30500` | `100.x.x.x:30500` |
| SeaweedFS | `<gpu-host>:8333` | `100.x.x.x:8333` |
| MinIO | `<nas-host>:9000` | `100.x.x.x:9000` |
| Redis | `<gpu-host>:6379` | `100.x.x.x:6379` |

## Network Configuration Files

### Generated Files

```
~/.titans/network_config.json    # Discovered endpoints
.env.titans                      # Environment variables
configs/mnemosyne_*.yaml            # Pre-configured setups
```

### Environment Variables

The setup creates these automatically:

```bash
# Ray cluster
RAY_ADDRESS=ray://best-discovered-ip:6379

# Experiment tracking
MLFLOW_TRACKING_URI=http://best-discovered-ip:30500

# Storage
SEAWEEDFS_ENDPOINT=s3://best-discovered-ip:8333
MINIO_ENDPOINT=s3://best-discovered-ip:9000
REDIS_URL=redis://best-discovered-ip:6379

# Kubernetes
KUBECONFIG=/home/user/.kube/microk8s-config

# Docker (for remote builds)
DOCKER_HOST=ssh://<user>@best-discovered-ip
```

## Common Scenarios

### Working Locally (Same Network)

```bash
# Everything uses <lan-subnet> addresses
python scripts/train_titans.py --config configs/mnemosyne_balanced.yaml
```

### Working Remotely (Tailscale)

```bash
# Same command, but uses 100.x.x.x addresses automatically
python scripts/train_titans.py --config configs/mnemosyne_balanced.yaml
```

### Switching Networks

```python
# Force refresh network discovery
from src.config.mnemosyne_config_networked import create_titans_config

config = create_titans_config("balanced")
config.refresh_networking()  # Rediscover best endpoints
```

## Troubleshooting

### Check Network Status

```bash
# Test all service connectivity
python -c "
from src.config.network_config import NetworkManager
nm = NetworkManager()
nm.print_status()
"
```

### Manual Network Test

```bash
# Test specific services
python -c "
from src.config.network_config import get_titans_endpoints
import pprint
pprint.pprint(get_titans_endpoints())
"
```

### Reset Network Config

```bash
# Clear saved config and rediscover
rm ~/.titans/network_config.json
python scripts/setup_networking.py
```

## Advanced Configuration

### Custom Endpoints

```python
# Override specific endpoints
from src.config.mnemosyne_config_networked import NetworkAwareTitansConfig
from src.config.network_config import NetworkEndpoint

config = NetworkAwareTitansConfig()

# Use custom MLflow server
config.training.mlflow_tracking_uri = "http://my-custom-server:5000"
```

### Multiple Environments

```bash
# Create environment-specific configs
export TITANS_ENV=remote
python scripts/setup_networking.py  # Uses different discovery logic
```

### Network Security

The system automatically:
- Prefers encrypted Tailscale connections
- Falls back gracefully to local network
- Tests connectivity before use
- Stores minimal connection info

## Integration with Existing Tools

### Ray Jobs

```python
import ray
from src.config.network_config import get_titans_endpoints

# Auto-connect to your Ray cluster
ray.init(address=get_titans_endpoints()["ray_address"])
```

### MLflow Experiments

```python
import mlflow
from src.config.network_config import get_titans_endpoints

# Auto-connect to your MLflow server
mlflow.set_tracking_uri(get_titans_endpoints()["mlflow_uri"])
```

### Docker Builds

```bash
# Use environment variables for remote builds
source .env.titans
docker context use remote
docker build -t titans-model .
```

## Tips

1. **Always run `setup_networking.py` after network changes**
2. **The system caches successful connections** for faster startup
3. **Tailscale hostnames are preferred** for stability
4. **Connection tests timeout after 2 seconds** to avoid hanging
5. **All configuration is stored locally** in `~/.titans/`

This setup ensures your Titans training works seamlessly whether you're at home or remote!
