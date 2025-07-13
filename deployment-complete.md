# SEDD Distributed Training Deployment Complete

## Architecture Overview

### Storage Layer (NAS: as6604t-b9cb)
- **MinIO S3**: Port 9000 (API) / 9001 (Console)
  - Credentials: <MINIO_KEY>/<MINIO_KEY>
  - Buckets: datasets, checkpoints, models
- **Redis**: Port 6379 (caching & metadata)

### Compute Layer (Workstation: <gpu-host>)
- **Ray Cluster**: All-in-one container
  - 2x GPUs (RTX 4070 Ti + RTX 3090)
  - Dashboard: http://<gpu-host>:8265
  - API: ray://<gpu-host>:10001

## Quick Start

### Test Cluster
```bash
python test-ray-cluster.py
```

### Start Training
```python
import ray
ray.init("ray://<gpu-host>:10001")
# Your training code here
```

### Access Data
```python
import boto3
s3 = boto3.client('s3',
    endpoint_url='http://as6604t-b9cb:9000',
    aws_access_key_id='<MINIO_KEY>',
    aws_secret_access_key='<MINIO_KEY>'
)
```

## Management Commands

```bash
# Check status
ssh <user>@<gpu-host> "docker ps"
ssh <user>@as6604t-b9cb "docker ps"

# View logs
ssh <user>@<gpu-host> "docker logs sedd-ray-cluster"

# Stop services
ssh <user>@<gpu-host> "docker stop sedd-ray-cluster"
ssh <user>@as6604t-b9cb "docker-compose -f storage-compose.yml down"
```
