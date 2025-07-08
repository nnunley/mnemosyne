# Ray Setup Guide for Remote GPU Training

## On Remote Machine 'ndn' (Linux with 2 GPUs)

### 1. Install Ray
```bash
# SSH into ndn
ssh ndn

# Install Ray with default dependencies
pip install "ray[default]"

# Verify GPUs are visible
nvidia-smi  # Should show 2 GPUs

# Check Python can see CUDA
python -c "import torch; print(f'GPUs: {torch.cuda.device_count()}')"
```

### 2. Start Ray Head Node
```bash
# Start Ray head node (runs on ndn)
ray start --head --dashboard-host 0.0.0.0 --port=6379

# You'll see output like:
# Ray runtime started.
# Next steps:
#   To connect to this Ray runtime from another node, run
#     ray start --address='<IP>:6379'
#   To connect to this Ray runtime from Python:
#     ray.init(address='ray://<IP>:10001')

# Note the IP address shown
```

### 3. Verify Ray is Running
```bash
# Check Ray status
ray status

# Should show:
# - Available resources (including GPUs)
# - Node information
```

## On Your Mac (Local Machine)

### 1. Install Ray Client
```bash
pip install "ray[default]"
```

### 2. Create Ray-Enabled Training Script

Save this as `ray_train_remote.py`:

```python
#!/usr/bin/env python3
"""Train diffusion model on remote GPUs using Ray."""

import ray
import torch
import json
from pathlib import Path

# Connect to Ray on ndn
# Replace <NDN_IP> with actual IP address of ndn
ray.init(address='ray://<NDN_IP>:10001')

print(f"Connected to Ray cluster!")
print(f"Available resources: {ray.available_resources()}")

@ray.remote(num_gpus=1)
def train_on_gpu(gpu_id, config_path, epochs=5):
    """Training function that runs on remote GPU."""
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    # Imports need to be inside the remote function
    from src.config import ModelConfig, TrainingConfig
    from src.training.trainer import MercuryTrainer

    # Load config
    with open(config_path, 'r') as f:
        opt_config = json.load(f)['best_config']

    # Adjust for GPU training
    opt_config['device'] = 'cuda'
    opt_config['num_epochs'] = epochs

    print(f"🚀 Training on GPU {gpu_id}")
    print(f"   Model: d_model={opt_config.get('d_model', 512)}")
    print(f"   Batch size: {opt_config.get('batch_size', 4)}")

    # Create trainer
    trainer = MercuryTrainer(
        learning_rate=opt_config.get('learning_rate', 1e-4),
        batch_size=opt_config.get('batch_size', 4),
        num_epochs=epochs,
        device='cuda',
        gradient_clip_norm=1.0
    )

    # Setup and train
    trainer.setup_dataset(max_samples=1000)  # Limit for testing
    trainer.setup_model()
    trainer.setup_optimizer()

    # Train
    trainer.train()

    # Save model
    save_path = f"models/gpu_{gpu_id}_trained"
    trainer.save_checkpoint(save_path)

    return f"Training completed on GPU {gpu_id}"

# Option 1: Train on single GPU
@ray.remote(num_gpus=1)
def single_gpu_train():
    """Use this for full model on one GPU."""
    return train_on_gpu.remote(0, "quality_results/optimization_results.json", epochs=10)

# Option 2: Data parallel training on both GPUs
@ray.remote(num_gpus=2)
def multi_gpu_train():
    """Use this for data parallel training across both GPUs."""
    from src.training.trainer import MercuryTrainer
    # Implementation for multi-GPU training
    pass

# Option 3: Hyperparameter search across GPUs
def distributed_hyperparam_search():
    """Run different configs on different GPUs."""
    configs = [
        {"batch_size": 4, "learning_rate": 1e-4},
        {"batch_size": 8, "learning_rate": 5e-5},
    ]

    futures = []
    for i, config in enumerate(configs):
        future = train_on_gpu.remote(gpu_id=i % 2, config=config)
        futures.append(future)

    results = ray.get(futures)
    return results

if __name__ == "__main__":
    print("🎯 Ray Remote Training Demo")
    print("=" * 50)

    # Run training on GPU 0
    result = ray.get(train_on_gpu.remote(0, "quality_results/optimization_results.json", epochs=1))
    print(result)

    ray.shutdown()
```

### 3. Test Connection
```python
# Simple test script
import ray
ray.init(address='ray://ndn:10001')  # or use IP address
print(ray.available_resources())
ray.shutdown()
```

## Running Training

### Option 1: Simple Remote Execution
```bash
# From your Mac
python ray_train_remote.py
```

### Option 2: Distributed Hyperparameter Optimization
```python
import ray
from ray import tune

ray.init(address='ray://ndn:10001')

# Distributed hyperparameter search
analysis = tune.run(
    train_function,
    config={
        "learning_rate": tune.loguniform(1e-5, 1e-3),
        "batch_size": tune.choice([2, 4, 8]),
    },
    resources_per_trial={"gpu": 1},
    num_samples=4,  # Run 4 different configs
)
```

### Option 3: Jupyter Notebook on Mac → GPUs on ndn
```python
# In Jupyter on your Mac
import ray
ray.init(address='ray://ndn:10001')

# Now any @ray.remote(num_gpus=1) function runs on ndn's GPUs
```

## Monitoring

1. **Ray Dashboard**: Open `http://ndn:8265` in browser
2. **GPU Usage**:
   ```bash
   ssh ndn nvidia-smi -l 1  # Monitor GPU usage
   ```
3. **Ray Status**:
   ```bash
   ray status  # On ndn
   ```

## Troubleshooting

1. **Connection refused**: Check firewall allows ports 6379, 10001, 8265
2. **GPUs not visible**: Ensure CUDA is properly installed
3. **Out of memory**: Reduce batch size or model size

## Clean Shutdown
```bash
# On ndn
ray stop
```
