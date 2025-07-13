# Mnemosyne Hyperparameter Configurations

## Overview

This document provides a comprehensive overview of all available hyperparameter configurations for the Mnemosyne project. We have **19 total configurations** covering all model combinations and optimization scenarios.

## Preset Configurations (7 total)

### 1. Baseline Configuration
- **Purpose**: Standard discrete diffusion model (Phase 1)
- **Features**: Core diffusion, no optimizations
- **Config**: `get_baseline_hyperparams()`
- **Model**: 768d, 12L, 12H
- **Parameters**: ~47M
- **Use Case**: Baseline comparison, initial development

### 2. Memory Configuration
- **Purpose**: Mnemosyne memory system enabled (Phase 2)
- **Features**: Test-time learning, episodic memory
- **Config**: `get_memory_hyperparams()`
- **Memory Layers**: [2, 5, 8, 11]
- **Use Case**: Memory-enhanced generation, few-shot learning

### 3. Efficiency Configuration
- **Purpose**: MLA + MoE optimizations (Phase 3)
- **Features**: KV cache compression, sparse experts
- **Config**: `get_efficiency_hyperparams()`
- **Efficient Layers**: [1, 3, 5, 7]
- **Use Case**: Large context, computational efficiency

### 4. Full Configuration
- **Purpose**: All features enabled
- **Features**: Memory + MLA + MoE
- **Config**: `get_full_hyperparams()`
- **Use Case**: Maximum capability, production deployment

### 5. Small Configuration
- **Purpose**: Testing and development
- **Features**: Reduced size for fast iteration
- **Config**: `get_small_hyperparams()`
- **Model**: 512d, 6L, 8H
- **Parameters**: ~21M

### 6. Large Configuration
- **Purpose**: Maximum performance
- **Features**: Scaled up architecture
- **Config**: `get_large_hyperparams()`
- **Model**: 1024d, 24L, 16H
- **Parameters**: ~128M

### 7. Distributed Configuration
- **Purpose**: Multi-GPU training
- **Features**: DDP, mixed precision, gradient checkpointing
- **Config**: `get_distributed_hyperparams()`
- **Use Case**: Ray cluster training

## Hyperparameter Sweeps (12 total)

### Learning Rate Sweep (5 configurations)
Optimizes learning rate for best convergence:
- `1e-5` - Conservative, stable training
- `3e-5` - Moderate, balanced approach
- `1e-4` - Standard transformer rate
- `3e-4` - Default Mnemosyne rate
- `1e-3` - Aggressive, fast convergence

**Usage**: `get_learning_rate_sweep()`

### Architecture Sweep (3 configurations)
Tests different model sizes:
- **Small**: 512d, 6L, 8H (~21M params)
- **Base**: 768d, 12L, 12H (~47M params)
- **Large**: 1024d, 18L, 16H (~128M params)

**Usage**: `get_architecture_sweep()`

### Efficiency Sweep (4 configurations)
Compares efficiency optimization combinations:
- **Baseline**: No optimizations
- **MLA Only**: Multi-Head Latent Attention
- **MoE Only**: Mixture of Experts
- **MLA+MoE**: Both optimizations

**Usage**: `get_efficiency_sweep()`

## Configuration Details

### Model Architecture Parameters
```yaml
model:
  vocab_size: 50257        # GPT-2 vocabulary
  d_model: 768            # Model dimension
  n_heads: 12             # Attention heads
  n_layers: 12            # Transformer layers
  d_ff: 3072             # Feedforward dimension
  max_seq_len: 2048      # Maximum sequence length
  dropout: 0.1           # Dropout rate
  use_rotary_embeddings: true
  use_flash_attention: true
```

### Diffusion Parameters
```yaml
diffusion:
  max_timesteps: 1000
  schedule_type: "cosine"      # cosine, linear, absorbing
  temperature: 1.0
  score_entropy_weight: 1.0
  loss_type: "score_entropy"   # score_entropy, elbo, hybrid
```

### Memory Parameters (Phase 2)
```yaml
memory:
  use_memory: false
  memory_layers: [2, 5, 8, 11]
  max_memories: 1000
  memory_decay: 0.95
  learning_rate_memory: 1e-3
  enable_test_time_learning: true
```

### Efficiency Parameters (Phase 3)
```yaml
efficiency:
  use_mla: false
  use_moe: false
  efficient_layers: [1, 3, 5, 7]
  mla_compression_ratio: 6.0
  moe_n_experts: 8
  moe_top_k: 2
  moe_load_balancing_weight: 0.01
```

### Training Parameters
```yaml
training:
  learning_rate: 3e-4
  batch_size: 32
  gradient_accumulation_steps: 1
  max_grad_norm: 1.0
  weight_decay: 0.1
  warmup_steps: 1000
  lr_schedule: "cosine_restarts"
  epochs: 10
```

## MLflow Integration

### Automatic Logging
All configurations automatically log:
- **83 hyperparameters** in flat format
- **Model architecture** visualization
- **Parameter breakdown** by component
- **Efficiency metrics** (compression ratios, expert utilization)
- **System information** (GPU, CPU, memory)
- **Git information** (commit hash, branch)

### Custom Metrics
- `efficiency.mla_compression_ratio`
- `efficiency.moe_expert_utilization`
- `memory.layers_percentage`
- `model.parameter_efficiency`
- `system.gpu_utilization`
- `training.grad_norm`

### Artifacts Logged
- `hyperparams.yaml` - Complete configuration
- `architecture.png` - Model visualization
- `generation_examples.json` - Sample outputs
- Model checkpoints with metadata

## Usage Examples

### Basic Usage
```python
from src.config.hyperparameters import get_full_hyperparams
from src.tracking.mlflow_enhanced import setup_experiment_tracking

# Get configuration
hyperparams = get_full_hyperparams()

# Set up tracking
tracker = setup_experiment_tracking(
    experiment_name="my_experiment",
    hyperparams=hyperparams,
    model=model
)

# Train with automatic logging
for step, batch in enumerate(dataloader):
    metrics = train_step(model, batch)
    tracker.log_training_metrics(metrics, step)
```

### Hyperparameter Sweep
```python
from src.config.hyperparameters import get_learning_rate_sweep

# Run learning rate sweep
for config in get_learning_rate_sweep():
    model = create_model(config)
    train_model(model, config)
```

### Custom Configuration
```python
from src.config.hyperparameters import MnemosyneHyperparams

# Create custom configuration
config = MnemosyneHyperparams()
config.model.d_model = 512
config.efficiency.use_mla = True
config.memory.use_memory = True
config.training.learning_rate = 1e-4

# Save for reproducibility
config.save("my_config.yaml")
```

## Model Performance Matrix

| Configuration | Parameters | Memory | Efficiency | Speed | Quality |
|---------------|------------|--------|------------|-------|---------|
| Baseline      | 47M        | ⭐     | ⭐         | ⭐⭐⭐ | ⭐⭐⭐   |
| Memory        | 47M        | ⭐⭐⭐   | ⭐         | ⭐⭐   | ⭐⭐⭐⭐  |
| Efficiency    | 50M        | ⭐⭐    | ⭐⭐⭐       | ⭐⭐⭐ | ⭐⭐⭐   |
| Full          | 50M        | ⭐⭐⭐   | ⭐⭐⭐       | ⭐⭐   | ⭐⭐⭐⭐⭐ |
| Small         | 21M        | ⭐     | ⭐         | ⭐⭐⭐⭐ | ⭐⭐     |
| Large         | 128M       | ⭐     | ⭐         | ⭐     | ⭐⭐⭐⭐⭐ |

## Deployment Recommendations

### Development
- **Small Configuration**: Fast iteration, debugging
- **Baseline Configuration**: Standard development

### Research
- **Memory Configuration**: Memory system experiments
- **Efficiency Configuration**: Optimization research
- **Sweep Configurations**: Hyperparameter optimization

### Production
- **Full Configuration**: Maximum capability
- **Distributed Configuration**: Multi-GPU deployment
- **Large Configuration**: Best quality requirements

## Next Steps

1. **Phase 4**: Add neurosymbolic and latent reasoning parameters
2. **Advanced Sweeps**: Add MoE expert count, MLA compression ratio sweeps
3. **Multi-Objective**: Pareto frontier optimization configs
4. **Domain-Specific**: Code, math, reasoning specialized configs

## Files

- `src/config/hyperparameters.py` - Configuration definitions
- `src/tracking/mlflow_enhanced.py` - Enhanced MLflow integration
- `test_hyperparameters_and_tracking.py` - Comprehensive tests
- `docs/hyperparameter_configurations.md` - This documentation

---

**Total Available Configurations: 19**
- 7 Preset configurations
- 5 Learning rate sweep
- 3 Architecture sweep
- 4 Efficiency sweep

All configurations include comprehensive MLflow tracing and are ready for distributed training on the Ray cluster.
