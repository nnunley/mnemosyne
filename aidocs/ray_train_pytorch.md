# Ray Train PyTorch Guide

## Key Concepts for Distributed PyTorch Training with Ray Train

### 1. Basic Structure
```python
def train_func():
    # Your model training code here
    model = ...
    model = ray.train.torch.prepare_model(model)
    
    # Data preparation
    data_loader = ray.train.torch.prepare_data_loader(data_loader)
    
    # Training loop with metrics reporting
    ray.train.report(metrics={"loss": loss.item()}, 
                     checkpoint=ray.train.Checkpoint.from_directory(checkpoint_dir))

# Launch distributed training
scaling_config = ray.train.ScalingConfig(num_workers=2, use_gpu=True)
trainer = ray.train.torch.TorchTrainer(train_func, scaling_config=scaling_config)
result = trainer.fit()
```

### 2. Model Preparation
Use `ray.train.torch.prepare_model()` to:
- Move model to correct device
- Wrap in `DistributedDataParallel`

### 3. Data Loader Configuration
Use `ray.train.torch.prepare_data_loader()` to:
- Add `DistributedSampler`
- Move batches to correct device

### 4. Metrics and Checkpointing
Use `ray.train.report()` to:
- Log intermediate metrics
- Save model checkpoints
- Track training progress

### 5. Scaling Configuration
`ScalingConfig` controls:
- Number of distributed workers
- GPU/CPU usage
```python
scaling_config = ray.train.ScalingConfig(
    num_workers=2,  # Distributed workers
    use_gpu=True    # Use GPUs
)
```

### 6. Persistent Storage
Use `RunConfig` to specify storage location:
```python
run_config = ray.train.RunConfig(
    storage_path="s3://bucket",  # Cloud storage
    name="unique_run_name"
)
```

## Best Practices
- Initialize large objects (datasets, models) within the training function
- Use Ray Train's preparation utilities for models and data loaders
- Report metrics regularly for monitoring
- Save checkpoints for fault tolerance