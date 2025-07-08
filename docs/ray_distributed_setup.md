# Ray Distributed Training Setup

## Overview

Ray enables distributed training across your Mac M2 and Linux workstation with 2 GPUs, providing:
- Seamless cluster management
- Automatic GPU allocation
- Fault-tolerant training
- Hyperparameter tuning at scale

## Hardware Configuration

### Head Node (Mac M2)
- **Role**: Development, coordination, light training
- **Resources**: 8 CPU cores, 16GB RAM
- **Use cases**:
  - Code development and testing
  - Ray cluster coordination
  - Small-scale experiments
  - Hyperparameter search coordination

### Worker Node (Linux Workstation)
- **Role**: Heavy training, multi-GPU experiments
- **Resources**: 16 CPU cores, 2 GPUs, 64GB RAM
- **Use cases**:
  - Full model training
  - Multi-GPU data parallel training
  - Large batch size experiments
  - Production model training

## Ray Setup Instructions

### 1. Install Ray on Both Machines
```bash
pip install "ray[default,train,tune,serve]==2.9.0"
```

### 2. Configure SSH Access
```bash
# On Mac (head node)
ssh-keygen -t rsa -b 4096
ssh-copy-id user@workstation.local
```

### 3. Start Ray Cluster

**On Mac (Head Node)**:
```bash
ray start --head --node-ip-address=$(hostname -I | awk '{print $1}') --port=6379
```

**On Linux Workstation (Worker)**:
```bash
ray start --address='mac.local:6379' --num-gpus=2
```

### 4. Verify Cluster
```python
import ray
ray.init(address='ray://mac.local:10001')
print(ray.cluster_resources())
# Should show: {'CPU': 24.0, 'GPU': 2.0, 'memory': 80e9}
```

## Training Configuration

### Basic Distributed Training
```python
import ray
from ray import train
from ray.train.torch import TorchTrainer
from ray.train import ScalingConfig

def train_func(config):
    # Your training loop here
    model = MercuryModel(config)
    # ... training code ...

trainer = TorchTrainer(
    train_func,
    scaling_config=ScalingConfig(
        num_workers=2,
        use_gpu=True,
        resources_per_worker={"GPU": 1}
    ),
    run_config=train.RunConfig(
        checkpoint_config=train.CheckpointConfig(
            num_to_keep=3,
            checkpoint_frequency=5
        )
    )
)

results = trainer.fit()
```

### Hyperparameter Tuning
```python
from ray import tune
from ray.tune.schedulers import ASHAScheduler

search_space = {
    "lr": tune.loguniform(1e-5, 1e-3),
    "batch_size": tune.choice([16, 32, 64]),
    "hidden_size": tune.choice([256, 512, 768]),
    "num_heads": tune.choice([8, 12, 16]),
    "schedule_type": tune.choice(["uniform", "absorb"])
}

tuner = tune.Tuner(
    trainable=trainer,
    param_space=search_space,
    tune_config=tune.TuneConfig(
        num_samples=20,
        scheduler=ASHAScheduler(
            time_attr="training_iteration",
            grace_period=5,
            reduction_factor=3
        )
    )
)

results = tuner.fit()
```

## Data Loading Strategy

### Distributed Data Loading
```python
import ray.data

# Load and shard data across workers
dataset = ray.data.read_parquet("s3://bucket/training_data/")
train_ds, val_ds = dataset.train_test_split(test_size=0.1)

# Each worker gets a shard
def train_func(config):
    train_shard = ray.train.get_dataset_shard("train")
    for batch in train_shard.iter_torch_batches(batch_size=32):
        # Training step
        pass
```

## Fault Tolerance

Ray automatically handles:
- Worker failures (restarts training from checkpoint)
- Network interruptions (retries communication)
- GPU errors (reallocates to healthy GPUs)

### Checkpoint Configuration
```python
checkpoint_config = train.CheckpointConfig(
    num_to_keep=3,
    checkpoint_frequency=5,
    checkpoint_at_end=True
)
```

## Monitoring

### Ray Dashboard
Access at `http://mac.local:8265` to monitor:
- Cluster resources
- Job progress
- GPU utilization
- Memory usage
- Training metrics

### Logging
```python
from ray.train import report

def train_func(config):
    for epoch in range(num_epochs):
        # ... training ...
        report({
            "loss": loss.item(),
            "perplexity": perplexity,
            "tokens_per_sec": tps
        })
```

## Best Practices

1. **Development Workflow**:
   - Develop on Mac with small data
   - Test distributed setup with synthetic data
   - Run full training on GPU cluster

2. **Resource Allocation**:
   - Reserve some CPU for Ray system processes
   - Don't oversubscribe GPU memory
   - Use gradient checkpointing for large models

3. **Data Management**:
   - Store data on shared filesystem or S3
   - Use Ray Data for efficient loading
   - Cache preprocessed data

4. **Debugging**:
   - Start with single worker
   - Use Ray's built-in debugger
   - Monitor logs on dashboard

## Common Commands

```bash
# Check cluster status
ray status

# Submit job
ray job submit --working-dir . -- python train.py

# Stop cluster
ray stop

# View logs
ray logs <job_id>

# Interactive development
ray attach cluster.yaml
python
>>> import ray
>>> ray.init()
```

## Troubleshooting

### Connection Issues
- Check firewall settings (ports 6379, 8265, 10001)
- Verify SSH keys are configured
- Ensure both machines are on same network

### GPU Not Detected
```bash
# On worker node
nvidia-smi  # Verify GPUs visible
ray start --num-gpus=2  # Explicitly set GPU count
```

### Memory Issues
- Use gradient accumulation for large batches
- Enable CPU offloading for optimizer states
- Reduce number of workers if OOM

This setup enables seamless distributed training across your heterogeneous hardware, maximizing utilization while maintaining development flexibility.
