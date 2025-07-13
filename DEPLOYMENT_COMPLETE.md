# 🎉 SEDD Distributed Training Deployment Complete!

## Current Status

### ✅ Storage Layer (NAS: as6604t-b9cb)
- **MinIO S3 Storage**: Running in Docker
  - API: http://as6604t-b9cb:9000
  - Console: http://as6604t-b9cb:9001
  - Credentials: `<MINIO_KEY>` / `<MINIO_KEY>`
  - Buckets: `datasets`, `checkpoints`, `models`
- **Redis Cache**: Running on port 6379

### ✅ Compute Layer (Workstation: <gpu-host>)
- **Ray Cluster**: Running natively (not in Docker)
  - Dashboard: http://<gpu-host>:8265
  - API: ray://<gpu-host>:10001
  - Resources: 16 CPUs, 2 GPUs, 84.74 GiB RAM
  - GPUs: RTX 4070 Ti + RTX 3090

## Quick Test

```bash
# Test Ray cluster
python test-ray-cluster.py

# Test S3 storage
python test-s3.py  # (need to pip install boto3 first)
```

## Architecture Diagram

```
┌─────────────────────────────────────────┐
│          SEDD Training Stack            │
├─────────────────────────────────────────┤
│  NAS (as6604t-b9cb)                    │
│  ├─ Docker: MinIO S3 Storage            │
│  │  ├─ /datasets    (training data)    │
│  │  ├─ /checkpoints (model saves)      │
│  │  └─ /models      (final models)     │
│  └─ Docker: Redis Cache                │
├─────────────────────────────────────────┤
│  Workstation (<gpu-host>)               │
│  └─ Native Ray Cluster                 │
│      ├─ 16 CPU cores                   │
│      ├─ 2x GPUs (RTX 4070Ti + 3090)   │
│      ├─ 84.74 GiB RAM                  │
│      └─ Dashboard on port 8265         │
└─────────────────────────────────────────┘
```

## Usage Examples

### Connect to Ray from Python
```python
import ray
ray.init(address="ray://<gpu-host>:10001")
print(f"Available GPUs: {ray.available_resources().get('GPU', 0)}")
```

### Access S3 Storage
```python
import boto3

s3 = boto3.client('s3',
    endpoint_url='http://as6604t-b9cb:9000',
    aws_access_key_id='<MINIO_KEY>',
    aws_secret_access_key='<MINIO_KEY>'
)

# List buckets
for bucket in s3.list_buckets()['Buckets']:
    print(bucket['Name'])
```

### Distributed Training Example
```python
import ray
from ray import train
from ray.train import ScalingConfig
from ray.train.torch import TorchTrainer

ray.init(address="ray://<gpu-host>:10001")

def train_func():
    # Your PyTorch training code here
    pass

trainer = TorchTrainer(
    train_func,
    scaling_config=ScalingConfig(
        num_workers=2,
        use_gpu=True,
        resources_per_worker={"GPU": 1}
    )
)

result = trainer.fit()
```

## Management Commands

```bash
# Check Ray status
ssh <user>@<gpu-host> "ray status"

# View Ray dashboard
open http://<gpu-host>:8265

# Check storage services
ssh <user>@as6604t-b9cb "docker ps"

# View MinIO console
open http://as6604t-b9cb:9001

# Stop storage services (if needed)
ssh <user>@as6604t-b9cb "docker stop sedd-minio sedd-redis"

# Restart storage services
ssh <user>@as6604t-b9cb "docker start sedd-minio sedd-redis"
```

## Next Steps

1. Install boto3 locally: `pip install boto3`
2. Test the cluster: `python test-ray-cluster.py`
3. Upload training data to MinIO
4. Start distributed training!

## Troubleshooting

- If Ray is not accessible, check firewall settings
- If MinIO is not accessible, ensure NAS allows connections on ports 9000/9001
- For GPU issues, check CUDA installation on workstation

---
Deployment completed successfully! The distributed training infrastructure is ready for use.
