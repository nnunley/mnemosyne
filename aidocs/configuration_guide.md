# Configuration Guide

## Overview

The project uses centralized configuration classes to manage all parameters, ensuring consistency and reducing duplication across the codebase.

## Model Configuration

### Basic Usage

```python
from src.config import ModelConfig

# Use default configuration
config = ModelConfig()

# Create model with config
model = MercuryModel(config=config)
```

### Pre-defined Configurations

```python
# Small model for testing/development
config = ModelConfig.small_config()
# vocab_size=1000, d_model=256, num_layers=4, num_heads=4

# Medium model for experiments
config = ModelConfig.medium_config()
# vocab_size=10000, d_model=512, num_layers=8, num_heads=8

# Large model for production
config = ModelConfig.large_config()
# vocab_size=50257, d_model=1024, num_layers=16, num_heads=16
```

### Custom Configuration

```python
config = ModelConfig(
    vocab_size=32000,        # Vocabulary size
    d_model=768,            # Hidden dimension
    num_layers=12,          # Transformer layers
    num_heads=12,           # Attention heads
    d_ff=3072,              # Feedforward dimension
    timesteps=1000,         # Diffusion steps
    max_seq_length=2048,    # Maximum sequence length
    dropout=0.1,            # Dropout rate
    schedule_type="absorb"  # Transition matrix type
)

# Validate configuration
config.validate()  # Raises ValueError if invalid
```

### Schedule Types

1. **linear**: Traditional linear beta schedule
   - Good for initial experiments
   - `beta_start=1e-4, beta_end=0.02`

2. **cosine**: Improved schedule from "Improved DDPM"
   - Better for most applications
   - Smoother noise distribution

3. **uniform**: SEDD's fully connected transitions
   - Any token can become any other
   - Good for general text

4. **absorb**: SEDD's MASK absorbing state
   - Tokens can become MASK
   - Good for infilling tasks

## Training Configuration

### Basic Setup

```python
from src.config import TrainingConfig

config = TrainingConfig(
    batch_size=32,
    learning_rate=1e-4,
    num_epochs=100,
    gradient_clip=1.0,
    warmup_steps=1000
)
```

### Distributed Training

```python
# For multi-GPU training
config = TrainingConfig(
    batch_size=64,           # Total batch size
    learning_rate=2e-4,      # Scaled learning rate
    num_epochs=50,
    gradient_accumulation=4,  # For large batches
    use_mixed_precision=True, # FP16 training
    distributed=True
)
```

### Checkpointing

```python
config = TrainingConfig(
    checkpoint_every=1000,    # Steps between checkpoints
    checkpoint_dir="./checkpoints/experiment1",
    keep_last_n=3,           # Keep only recent checkpoints
    save_best=True,          # Save best by validation loss
    resume_from="./checkpoints/experiment1/latest.pt"
)
```

### Logging and Monitoring

```python
config = TrainingConfig(
    log_every=100,           # Log frequency
    eval_every=500,          # Validation frequency
    use_wandb=True,          # Weights & Biases logging
    wandb_project="mercury-sedd",
    wandb_entity="your-team",
    tensorboard_dir="./logs"
)
```

## Dataset Configuration

### Text Dataset

```python
from src.config import DatasetConfig

config = DatasetConfig(
    data_path="./data/code_dataset",
    tokenizer="gpt2",
    max_length=512,
    train_split=0.9,
    val_split=0.05,
    test_split=0.05,
    cache_dir="./cache"
)
```

### Preprocessing Options

```python
config = DatasetConfig(
    # Tokenization
    tokenizer="gpt2",
    vocab_size=50257,
    add_special_tokens=True,

    # Sequence handling
    max_length=1024,
    truncation=True,
    padding="max_length",

    # Data augmentation
    random_truncate=True,
    truncate_range=(256, 1024),

    # Filtering
    min_length=50,
    filter_empty=True
)
```

## Optimization Configuration

### Hyperparameter Search

```python
from src.optimization.integration import OptimizationConfig

config = OptimizationConfig(
    # Search space
    param_space={
        "learning_rate": ("continuous", 1e-5, 1e-3, "log"),
        "batch_size": ("discrete", [16, 32, 64, 128]),
        "d_model": ("discrete", [512, 768, 1024]),
        "num_layers": ("discrete", range(8, 17, 2)),
        "schedule_type": ("categorical", ["uniform", "absorb"])
    },

    # Optimization settings
    num_trials=100,
    strategy="bayesian",  # or "random", "grid", "evolutionary"
    metric="perplexity",
    mode="min",

    # Resources
    gpus_per_trial=1,
    cpus_per_trial=4,
    max_concurrent_trials=4
)
```

### Using Presets

```python
# Quality-focused optimization
from src.optimization.presets.quality import get_quality_config
config = get_quality_config()

# Performance-focused optimization
from src.optimization.presets.performance import get_performance_config
config = get_performance_config()

# Balanced optimization
from src.optimization.presets.balanced import get_balanced_config
config = get_balanced_config()
```

## Ray Configuration

### Cluster Setup

```yaml
# ray_config/cluster.yaml
cluster_name: mercury-sedd-cluster

# Head node (Mac M2)
head_node:
  node_ip: 192.168.1.100
  resources:
    CPU: 8
    memory: 16_000_000_000  # 16GB

# Worker nodes (Linux workstation)
worker_nodes:
  - node_ip: 192.168.1.101
    resources:
      CPU: 16
      GPU: 2
      memory: 64_000_000_000  # 64GB
```

### Training Configuration

```python
# ray_config/train_config.py
from ray.train import ScalingConfig, RunConfig, CheckpointConfig

scaling_config = ScalingConfig(
    num_workers=2,
    use_gpu=True,
    resources_per_worker={
        "CPU": 4,
        "GPU": 1
    }
)

run_config = RunConfig(
    name="mercury-sedd-training",
    storage_path="/shared/ray_results",
    checkpoint_config=CheckpointConfig(
        checkpoint_frequency=5,
        checkpoint_at_end=True,
        num_to_keep=3
    )
)
```

## Environment Variables

### Required

```bash
# For distributed training
export RAY_ADDRESS="ray://head-node:10001"

# For GPU selection
export CUDA_VISIBLE_DEVICES="0,1"
```

### Optional

```bash
# Weights & Biases
export WANDB_API_KEY="your-api-key"
export WANDB_MODE="offline"  # For offline logging

# Performance tuning
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:512"

# Debugging
export CUDA_LAUNCH_BLOCKING=1  # For better error messages
export TORCH_DISTRIBUTED_DEBUG="DETAIL"
```

## Configuration Files

### YAML Format

```yaml
# configs/experiment1.yaml
model:
  vocab_size: 50257
  d_model: 768
  num_layers: 12
  num_heads: 12
  schedule_type: absorb

training:
  batch_size: 32
  learning_rate: 0.0001
  num_epochs: 100
  gradient_clip: 1.0

dataset:
  data_path: ./data/code
  tokenizer: gpt2
  max_length: 512
```

### Loading Configurations

```python
import yaml
from src.config import ModelConfig, TrainingConfig

# Load from YAML
with open("configs/experiment1.yaml", "r") as f:
    config_dict = yaml.safe_load(f)

model_config = ModelConfig(**config_dict["model"])
training_config = TrainingConfig(**config_dict["training"])
```

## Best Practices

1. **Always validate configurations**
   ```python
   config.validate()  # Catches errors early
   ```

2. **Use type hints**
   ```python
   def train(config: TrainingConfig) -> None:
       # Type safety and IDE support
   ```

3. **Document custom configurations**
   ```python
   config = ModelConfig(
       d_model=896,  # Non-standard size for memory efficiency
       # ... other parameters
   )
   ```

4. **Version control configurations**
   - Save configs with checkpoints
   - Track in git for reproducibility

5. **Environment-specific configs**
   ```python
   if torch.cuda.is_available():
       config.batch_size = 64
   else:
       config.batch_size = 8
   ```
