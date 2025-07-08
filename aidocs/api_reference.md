# API Reference

## Core Classes

### MercuryModel

Main diffusion model class that combines Mercury's parallel generation with SEDD's score entropy.

```python
class MercuryModel(nn.Module):
    def __init__(self, config: ModelConfig = None, **kwargs):
        """
        Initialize Mercury diffusion model.

        Args:
            config: ModelConfig object with model parameters
            **kwargs: Individual parameters (for backward compatibility)
                - vocab_size: Vocabulary size
                - d_model: Hidden dimension
                - num_layers: Number of transformer layers
                - num_heads: Number of attention heads
                - d_ff: Feedforward dimension
                - timesteps: Number of diffusion timesteps
                - max_seq_length: Maximum sequence length
                - dropout: Dropout probability
                - schedule_type: 'linear', 'cosine', 'uniform', or 'absorb'
        """
```

#### Key Methods

```python
def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
    """
    Forward pass outputting log probability ratios.

    Args:
        x: Input tokens [batch_size, seq_length]
        timesteps: Diffusion timesteps [batch_size]

    Returns:
        Log probability ratios [batch_size, seq_length, vocab_size]
    """

def sample(self,
          batch_size: int = 1,
          seq_length: int = None,
          num_steps: int = None,
          temperature: float = 1.0,
          device: str = None,
          sampling_method: str = 'tweedie') -> torch.Tensor:
    """
    Generate samples using diffusion sampling.

    Args:
        batch_size: Number of sequences to generate
        seq_length: Length of sequences
        num_steps: Number of denoising steps
        temperature: Sampling temperature
        device: Device to run on
        sampling_method: 'standard' or 'tweedie'

    Returns:
        Generated token sequences [batch_size, seq_length]
    """

def infill(self,
          partial_sequence: torch.Tensor,
          mask: torch.Tensor,
          num_steps: int = None) -> torch.Tensor:
    """
    Infill masked positions in a sequence.

    Args:
        partial_sequence: Sequence with some positions filled
        mask: Binary mask (1 = infill, 0 = keep)
        num_steps: Number of denoising steps

    Returns:
        Completed sequence
    """
```

### ModelConfig

Centralized configuration for all model parameters.

```python
@dataclass
class ModelConfig:
    vocab_size: int = 50257
    d_model: int = 768
    num_layers: int = 12
    num_heads: int = 12
    d_ff: int = 3072
    timesteps: int = 1000
    max_seq_length: int = 1024
    dropout: float = 0.1
    schedule_type: str = "cosine"  # or "linear", "uniform", "absorb"

    def validate(self):
        """Validate configuration parameters."""

    @classmethod
    def small_config(cls):
        """Returns a small configuration for testing."""

    @classmethod
    def medium_config(cls):
        """Returns a medium configuration."""

    @classmethod
    def large_config(cls):
        """Returns a large configuration."""
```

### NoiseSchedule

Manages diffusion noise schedules and transition matrices.

```python
class NoiseSchedule:
    def __init__(self,
                 timesteps: int = 1000,
                 schedule_type: str = "linear",
                 beta_start: float = 1e-4,
                 beta_end: float = 0.02):
        """
        Initialize noise schedule.

        Args:
            timesteps: Number of diffusion steps
            schedule_type: 'linear', 'cosine', 'uniform', or 'absorb'
            beta_start: Starting beta (for linear)
            beta_end: Ending beta (for linear)
        """

    def get_transition_matrix(self, t: int) -> torch.Tensor:
        """Get transition matrix Q_t for timestep t."""

    def forward_diffusion(self,
                         x0: torch.Tensor,
                         t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply forward diffusion process."""
```

### ScoreEntropyLoss

Implementation of SEDD's score entropy loss.

```python
class ScoreEntropyLoss(nn.Module):
    def __init__(self, noise_schedule: NoiseSchedule):
        """
        Initialize score entropy loss.

        Args:
            noise_schedule: NoiseSchedule instance
        """

    def forward(self,
               model_output: torch.Tensor,
               x0: torch.Tensor,
               xt: torch.Tensor,
               t: torch.Tensor) -> torch.Tensor:
        """
        Compute denoising score entropy loss.

        Args:
            model_output: Log probability ratios from model
            x0: Clean data
            xt: Noisy data at timestep t
            t: Timesteps

        Returns:
            Scalar loss value
        """
```

### MercuryTrainer

Training loop with distributed support.

```python
class MercuryTrainer:
    def __init__(self,
                model: MercuryModel,
                config: TrainingConfig,
                device: str = "auto"):
        """
        Initialize trainer.

        Args:
            model: MercuryModel instance
            config: TrainingConfig with training parameters
            device: Device to train on
        """

    def train(self,
             train_dataset: Dataset,
             val_dataset: Optional[Dataset] = None,
             use_ray: bool = False) -> Dict[str, List[float]]:
        """
        Train the model.

        Args:
            train_dataset: Training dataset
            val_dataset: Optional validation dataset
            use_ray: Whether to use Ray for distributed training

        Returns:
            Dictionary of training metrics
        """
```

### TrainingConfig

Configuration for training parameters.

```python
@dataclass
class TrainingConfig:
    batch_size: int = 32
    learning_rate: float = 1e-4
    num_epochs: int = 100
    gradient_clip: float = 1.0
    warmup_steps: int = 1000
    checkpoint_every: int = 1000
    eval_every: int = 500
    log_every: int = 100
    use_wandb: bool = False
    checkpoint_dir: str = "./checkpoints"
```

## Optimization Framework

### HyperparameterOptimizer

Flexible hyperparameter optimization with multiple strategies.

```python
class HyperparameterOptimizer:
    def __init__(self,
                param_space: Dict[str, HyperparameterType],
                objective_function: Callable,
                strategy: str = "random",
                num_trials: int = 100):
        """
        Initialize optimizer.

        Args:
            param_space: Dictionary of hyperparameters
            objective_function: Function to optimize
            strategy: 'grid', 'random', 'bayesian', 'evolutionary', etc.
            num_trials: Number of optimization trials
        """

    def optimize(self, **kwargs) -> OptimizationResult:
        """Run optimization and return best parameters."""
```

### Optimization Presets

Pre-configured optimization strategies:

```python
# Quality-focused optimization
from src.optimization.presets.quality import quality_preset

# Performance-focused optimization
from src.optimization.presets.performance import performance_preset

# Balanced optimization
from src.optimization.presets.balanced import balanced_preset
```

## Utility Functions

### Device Management

```python
from src.utils import DeviceManager

# Automatic device selection
device = DeviceManager.get_device("auto")

# Move tensors to device
tensor = DeviceManager.move_to_device(tensor, device)
```

### Text Processing

```python
from src.utils import IntelligentTextChunker

# Chunk text intelligently
chunker = IntelligentTextChunker(
    target_chunk_size=512,
    min_chunk_size=256,
    max_chunk_size=1024
)
chunks = chunker.chunk_text(long_text)
```

### Validation

```python
from src.utils import ComponentValidator

# Validate training components
validator = ComponentValidator()
validator.validate_components(
    model=model,
    optimizer=optimizer,
    dataset=dataset
)
```

## Ray Integration

### Distributed Training

```python
from ray.train.torch import TorchTrainer
from ray.train import ScalingConfig

trainer = TorchTrainer(
    train_loop_per_worker,
    scaling_config=ScalingConfig(
        num_workers=2,
        use_gpu=True,
        resources_per_worker={"GPU": 1}
    )
)
results = trainer.fit()
```

### Hyperparameter Tuning

```python
from ray import tune

config = {
    "lr": tune.loguniform(1e-5, 1e-3),
    "batch_size": tune.choice([16, 32, 64]),
    "d_model": tune.choice([512, 768, 1024])
}

tuner = tune.Tuner(
    trainable,
    param_space=config,
    tune_config=tune.TuneConfig(num_samples=20)
)
results = tuner.fit()
```

## Command Line Interface

### Training

```bash
python train.py \
    --config configs/small_model.yaml \
    --dataset path/to/dataset \
    --output checkpoints/experiment1
```

### Generation

```bash
python generate.py \
    --model checkpoints/best_model.pt \
    --prompt "The future of AI" \
    --num_samples 5 \
    --temperature 0.8
```

### Optimization

```bash
python optimize.py \
    --preset quality \
    --num_trials 100 \
    --output optimization_results/
```
