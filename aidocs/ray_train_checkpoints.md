# Ray Train Checkpointing Guide

## Overview
- **Purpose**: Save training progress, store best model weights, enable fault tolerance
- **Checkpoint**: A directory that can be local or remote (e.g., cloud storage)

## Key Checkpointing Practices
1. Save model state to a local temporary directory
2. Create a `Checkpoint` from the directory
3. Report checkpoint using `ray.train.report(metrics, checkpoint=...)`

## Saving Checkpoints Example (PyTorch)
```python
import tempfile
import os
import torch
from ray.train import Checkpoint
import ray.train as train

# During training loop
with tempfile.TemporaryDirectory() as temp_checkpoint_dir:
    checkpoint = None
    if train.get_context().get_world_rank() == 0:
        # Save model state
        torch.save(model.state_dict(), 
                   os.path.join(temp_checkpoint_dir, "model.pt"))
        
        # Save optimizer state (optional)
        torch.save(optimizer.state_dict(), 
                   os.path.join(temp_checkpoint_dir, "optimizer.pt"))
        
        # Save other training state (optional)
        torch.save({
            "epoch": epoch,
            "lr": lr,
            "global_step": global_step
        }, os.path.join(temp_checkpoint_dir, "state.pt"))
        
        checkpoint = Checkpoint.from_directory(temp_checkpoint_dir)
    
    # Report metrics with checkpoint
    train.report({"loss": loss, "accuracy": accuracy}, checkpoint=checkpoint)
```

## Distributed Checkpointing Benefits
- Faster parallel uploads
- Avoids gathering full model to single worker's memory
- Ideal for model-parallel training strategies

## Checkpoint Configuration
```python
from ray.train import CheckpointConfig

checkpoint_config = CheckpointConfig(
    num_to_keep=3,  # Keep top 3 checkpoints
    checkpoint_score_attribute="accuracy",  # Metric to determine best checkpoints
    checkpoint_score_order="max",  # Higher is better for accuracy
)
```

## Restoring Training
```python
def train_func(config):
    # Get checkpoint if resuming
    checkpoint = train.get_checkpoint()
    
    if checkpoint:
        with checkpoint.as_directory() as checkpoint_dir:
            # Load model state
            model.load_state_dict(
                torch.load(os.path.join(checkpoint_dir, "model.pt"))
            )
            
            # Load optimizer state
            optimizer.load_state_dict(
                torch.load(os.path.join(checkpoint_dir, "optimizer.pt"))
            )
            
            # Load training state
            state = torch.load(os.path.join(checkpoint_dir, "state.pt"))
            start_epoch = state["epoch"] + 1
```

## Cloud Storage Integration
```python
from ray.train import RunConfig

run_config = RunConfig(
    storage_path="s3://my-bucket/ray-results",  # Or any cloud storage
    checkpoint_config=checkpoint_config,
)
```

## Supported Frameworks
- Native PyTorch
- PyTorch Lightning
- Hugging Face Transformers
- TensorFlow/Keras
- XGBoost