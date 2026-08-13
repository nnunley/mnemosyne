# API Reference

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


## Overview

This document provides comprehensive API documentation for the Mercury-SEDD Diffusion Model project. The API is organized into several main modules:

- **Models**: Core diffusion models and architectures
- **Training**: Training loops, metrics, and optimization
- **Data**: Dataset loading and processing
- **Configuration**: Configuration management systems
- **Utilities**: Helper functions and tools
- **Visualization**: Model visualization and analysis tools
- **Conversational**: Chat interface and text generation

---

## Core Modules

### `src.models` - Model Implementations

#### Base Classes

##### `DiffusionModel` (Protocol)
```python
from src.models.base import DiffusionModel
```

**Purpose**: Protocol defining the interface for all diffusion models.

**Key Methods**:
- `add_noise(x: Tensor, t: Tensor) -> Tensor`: Add noise to clean data
- `denoise(x: Tensor, t: Tensor, **kwargs) -> Tensor`: Denoise data at timestep
- `sample(shape: Tuple[int, ...], **kwargs) -> Tensor`: Generate samples
- `loss(x: Tensor, **kwargs) -> Tensor`: Compute training loss

##### `BaseDiffusionModel` (Abstract Base Class)
```python
from src.models.base import BaseDiffusionModel
```

**Purpose**: Abstract base implementation providing common diffusion functionality.

**Constructor**:
```python
BaseDiffusionModel(config: Dict[str, Any])
```

**Key Methods**:
- `forward(x: Tensor, t: Tensor) -> Tensor`: Forward pass through model
- `configure_optimizers() -> Dict[str, Any]`: Setup optimizers and schedulers
- `training_step(batch: Dict[str, Tensor]) -> Tensor`: Single training step

#### Shared Components

##### `RotaryPositionalEmbedding`
```python
from src.models.components import RotaryPositionalEmbedding
```

**Purpose**: Rotary positional embeddings (RoPE) for transformer models.

**Constructor**:
```python
RotaryPositionalEmbedding(
    dim: int,
    max_seq_len: int = 8192,
    base: float = 10000.0
)
```

**Methods**:
- `forward(x: Tensor, seq_len: Optional[int] = None) -> Tensor`: Apply rotary embeddings

##### `MultiHeadAttention`
```python
from src.models.components import MultiHeadAttention
```

**Purpose**: Multi-head attention mechanism with optional flash attention.

**Constructor**:
```python
MultiHeadAttention(
    embed_dim: int,
    num_heads: int,
    dropout: float = 0.0,
    use_flash_attention: bool = False,
    use_rotary: bool = False
)
```

##### `TransformerStack`
```python
from src.models.components import TransformerStack
```

**Purpose**: Stack of transformer layers with shared components.

**Constructor**:
```python
TransformerStack(
    num_layers: int,
    embed_dim: int,
    num_heads: int,
    dropout: float = 0.0,
    use_flash_attention: bool = False,
    use_rotary: bool = False
)
```

#### Specific Model Implementations

##### `RefactoredSEDDModel`
```python
from src.models.refactored_sedd import RefactoredSEDDModel
```

**Purpose**: SEDD model using new architecture with score entropy loss.

**Constructor**:
```python
RefactoredSEDDModel(config: SimplifiedConfig)
```

**Key Methods**:
- `score_network(x: Tensor, t: Tensor) -> Tensor`: Score network prediction
- `sample(shape: Tuple[int, ...], **kwargs) -> Tensor`: Tweedie-based sampling
- `loss(x: Tensor, **kwargs) -> Tensor`: Score entropy loss computation

##### `MercuryModel`
```python
from src.models.mercury import MercuryModel
```

**Purpose**: Mercury parallel generation model implementation.

**Key Features**:
- Parallel token generation
- Coarse-to-fine refinement
- High-speed inference (1000+ tokens/sec)

##### `MnemosyneModel`
```python
from src.models.mnemosyne_model import MnemosyneModel
```

**Purpose**: Memory-augmented model with test-time learning.

**Key Features**:
- Long-term memory mechanism
- Surprise-based storage
- 2M+ token context handling

---

### `src.config` - Configuration Management

#### Simplified Configuration System

##### `SimplifiedConfig`
```python
from src.config.simplified_config import SimplifiedConfig
```

**Purpose**: Three-level configuration system (model, training, runtime).

**Constructor**:
```python
SimplifiedConfig(
    model: ModelConfig = None,
    training: TrainingConfig = None,
    runtime: RuntimeConfig = None
)
```

**Class Methods**:
- `from_preset(preset: str) -> SimplifiedConfig`: Load preset configuration
- `from_dict(data: Dict[str, Any]) -> SimplifiedConfig`: Create from dictionary
- `from_yaml(path: str) -> SimplifiedConfig`: Load from YAML file

**Available Presets**:
- `"debug"`: Fast iteration with minimal resources
- `"research"`: Balanced configuration for experimentation
- `"production"`: Optimized for deployment
- `"custom"`: User-defined configuration

##### `ModelConfig`
```python
from src.config.simplified_config import ModelConfig
```

**Purpose**: Model architecture configuration.

**Key Fields**:
```python
vocab_size: int = 50257
embed_dim: int = 768
num_layers: int = 12
num_heads: int = 12
max_seq_len: int = 1024
dropout: float = 0.1
use_flash_attention: bool = False
use_rotary: bool = True
```

##### `TrainingConfig`
```python
from src.config.simplified_config import TrainingConfig
```

**Purpose**: Training loop configuration.

**Key Fields**:
```python
learning_rate: float = 1e-4
batch_size: int = 8
num_epochs: int = 10
max_steps: Optional[int] = None
weight_decay: float = 0.01
gradient_clip_norm: float = 1.0
warmup_steps: int = 1000
```

##### `RuntimeConfig`
```python
from src.config.simplified_config import RuntimeConfig
```

**Purpose**: Runtime environment configuration.

**Key Fields**:
```python
device: str = "auto"
mixed_precision: bool = True
compile_model: bool = False
seed: int = 42
log_level: str = "INFO"
checkpoint_dir: str = "checkpoints"
```

---

### `src.training` - Training Framework

#### Core Training Classes

##### `MercuryTrainer`
```python
from src.training.trainer import MercuryTrainer
```

**Purpose**: Main training loop for diffusion models.

**Constructor**:
```python
MercuryTrainer(
    model: nn.Module,
    config: TrainingConfig,
    train_dataset: Dataset,
    val_dataset: Optional[Dataset] = None
)
```

**Key Methods**:
- `train() -> Dict[str, float]`: Run full training loop
- `validate() -> Dict[str, float]`: Run validation
- `save_checkpoint(path: str) -> None`: Save model checkpoint
- `load_checkpoint(path: str) -> None`: Load model checkpoint

#### Metrics and Evaluation

##### `SamplingQualityMetrics`
```python
from src.training.sampling_quality_metrics import SamplingQualityMetrics
```

**Purpose**: Comprehensive evaluation metrics for generated samples.

**Methods**:
- `compute_mauve_score(generated: List[str], reference: List[str]) -> float`
- `compute_bleu_scores(generated: List[str], reference: List[str]) -> Dict[str, float]`
- `compute_perplexity(model: nn.Module, texts: List[str]) -> float`
- `compute_diversity_metrics(texts: List[str]) -> Dict[str, float]`

##### `SEDDMLflowMetrics`
```python
from src.training.sedd_mlflow_metrics import SEDDMLflowMetrics
```

**Purpose**: SEDD-specific metrics tracking with MLflow integration.

**Methods**:
- `log_loss_components(loss_dict: Dict[str, float]) -> None`
- `log_sampling_metrics(samples: List[str]) -> None`
- `log_model_architecture(model: nn.Module) -> None`

---

### `src.data` - Data Loading and Processing

#### Dataset Classes

##### `ExercismDataset`
```python
from src.data.exercism_dataset import ExercismDataset
```

**Purpose**: Exercism programming problems dataset loader.

**Constructor**:
```python
ExercismDataset(
    data_dir: str = "data",
    split: str = "train",
    max_samples: Optional[int] = None,
    max_length: int = 512,
    languages: Optional[List[str]] = None
)
```

**Methods**:
- `__len__() -> int`: Get dataset size
- `__getitem__(idx: int) -> Dict[str, Tensor]`: Get single sample
- `get_statistics() -> Dict[str, Any]`: Get dataset statistics

##### `UnifiedDataset`
```python
from src.data.unified_dataset import UnifiedDataset
```

**Purpose**: Unified interface for multiple dataset sources.

**Supported Sources**:
- Exercism programming problems
- Code conversations
- Text generation datasets
- Custom data formats

#### Data Processing Utilities

##### `IntelligentTextChunker`
```python
from src.conversational import IntelligentTextChunker
```

**Purpose**: Smart text splitting for large document processing.

**Constructor**:
```python
IntelligentTextChunker(
    max_chunk_size: int = 512,
    overlap_size: int = 64,
    preserve_sentences: bool = True
)
```

**Methods**:
- `chunk_text(text: str) -> List[str]`: Split text into chunks
- `merge_chunks(chunks: List[str]) -> str`: Reconstruct text from chunks

---

### `src.visualization` - Visualization Tools

##### `DiffusionVisualizer`
```python
from src.visualization import DiffusionVisualizer
```

**Purpose**: Interactive visualization of diffusion processes.

**Constructor**:
```python
DiffusionVisualizer(
    model: nn.Module,
    tokenizer: Any,
    device: str = "auto"
)
```

**Key Methods**:
- `capture_denoising_process(prompt_text: str, seq_len: int, num_steps: int) -> Dict`
- `create_interactive_visualization(data: Dict) -> Figure`
- `save_visualization_gif(filename: str, fps: int = 2) -> None`
- `create_static_summary(data: Dict) -> Figure`

##### `TokenEvolutionVisualizer`
```python
from src.visualization import TokenEvolutionVisualizer
```

**Purpose**: Track and visualize how specific tokens evolve during denoising.

**Methods**:
- `track_token_evolution(prompt_text: str, target_positions: List[int], num_steps: int) -> Dict`
- `visualize_token_evolution(evolution_data: Dict) -> Figure`

---

### `src.conversational` - Conversational Interface

##### `ConversationalInterface`
```python
from src.conversational import ConversationalInterface
```

**Purpose**: High-level chat interface with context management.

**Constructor**:
```python
ConversationalInterface(
    model: nn.Module,
    tokenizer: Any,
    max_history: int = 10,
    temperature: float = 0.8
)
```

**Key Methods**:
- `chat(user_input: str) -> str`: Single turn conversation
- `multi_turn_chat(inputs: List[str]) -> List[str]`: Multi-turn conversation
- `generate_long_response(user_input: str, target_length: int, chunk_size: int) -> str`
- `clear_history() -> None`: Clear conversation history
- `save_conversation(filepath: str) -> None`: Save conversation to file
- `load_conversation(filepath: str) -> None`: Load conversation from file

##### `ConversationalCLI`
```python
from src.conversational import ConversationalCLI
```

**Purpose**: Interactive command-line chat interface.

**Available Commands**:
- `help`: Show available commands
- `clear`: Clear conversation history
- `status`: Show conversation status
- `settings`: View/update settings
- `save <filename>`: Save conversation
- `load <filename>`: Load conversation
- `exit`: Exit the interface

---

## Optimization and Hyperparameter Tuning

### `src.optimization` - Advanced Optimization

##### `HyperparameterOptimizer`
```python
from src.optimization.hyperparams import HyperparameterOptimizer
```

**Purpose**: Advanced hyperparameter optimization with multiple strategies.

**Supported Strategies**:
- Bayesian Optimization
- Particle Swarm Optimization (PSO)
- Differential Evolution
- Grid Search
- Random Search

**Constructor**:
```python
HyperparameterOptimizer(
    strategy: str = "bayesian",
    n_trials: int = 100,
    objective: str = "loss",
    direction: str = "minimize"
)
```

**Key Methods**:
- `optimize(config_space: Dict, train_func: Callable) -> Dict`
- `suggest_trial() -> Dict`: Get next trial parameters
- `report_result(params: Dict, result: float) -> None`: Report trial result

##### Optimization Presets
```python
# Quality-focused optimization
from src.optimization.presets.quality import QualityOptimizationPreset

# Performance-focused optimization
from src.optimization.presets.performance import PerformanceOptimizationPreset

# Unified optimization
from src.optimization.presets.unified import UnifiedOptimizationPreset
```

---

## Utility Functions

### `src.utils` - Core Utilities

##### `DeviceManager`
```python
from src.utils import DeviceManager
```

**Static Methods**:
- `get_device(device: str = "auto") -> torch.device`: Auto-detect best device
- `move_to_device(obj: Any, device: torch.device) -> Any`: Move object to device
- `get_device_info() -> Dict[str, Any]`: Get device information

##### `ModelUtils`
```python
from src.utils import ModelUtils
```

**Static Methods**:
- `count_parameters(model: nn.Module) -> int`: Count model parameters
- `get_model_size(model: nn.Module) -> str`: Get human-readable model size
- `freeze_layers(model: nn.Module, layer_names: List[str]) -> None`: Freeze specific layers

---

## Factory Functions

### Model Creation

```python
# Create SEDD model
from src.models.refactored_sedd import create_sedd_model
model = create_sedd_model(config)

# Create model from config
from src.models.components import create_model_from_config
model = create_model_from_config(config, model_type="sedd")

# Create conversational interface
from src.conversational import create_conversational_interface
interface = create_conversational_interface(tokenizer=tokenizer)

# Create visualization demo
from src.visualization import create_diffusion_demo
results = create_diffusion_demo(model, tokenizer, prompt="Hello world")
```

---

## Command Line Interfaces

### Hermes CLI
```bash
# Main CLI interface
python hermes.py optimize quality --strategy bayesian --trials 20
python hermes.py train from-config config.json
python hermes.py demo generate --prompt "def hello():" --length 100
python hermes.py utils info
```

### Direct Scripts
```bash
# Training
python train.py

# Generation
python generate.py --num-samples 5 --max-length 150

# Visualization
python visualization_demo.py --demo basic

# Conversational interface
python conversational_demo.py
```

---

## Error Handling and Logging

### Common Exceptions

```python
from src.config import ConfigurationError
from src.training import TrainingError
from src.models import ModelError
```

### Logging Configuration

```python
import logging
from src.utils import setup_logging

# Setup project logging
setup_logging(level="INFO", log_file="training.log")

# Get logger
logger = logging.getLogger("diffusion_model")
logger.info("Training started")
```

---

## Examples and Usage Patterns

### Basic Training Example
```python
from src.config.simplified_config import SimplifiedConfig
from src.models.refactored_sedd import create_sedd_model
from src.training.trainer import MercuryTrainer
from src.data.exercism_dataset import ExercismDataset

# Load configuration
config = SimplifiedConfig.from_preset("research")

# Create model and dataset
model = create_sedd_model(config)
dataset = ExercismDataset(max_samples=1000)

# Train model
trainer = MercuryTrainer(model, config.training, dataset)
results = trainer.train()
```

### Advanced Optimization Example
```python
from src.optimization.hyperparams import HyperparameterOptimizer
from src.optimization.presets.quality import QualityOptimizationPreset

# Setup optimization
optimizer = HyperparameterOptimizer(strategy="bayesian", n_trials=50)
preset = QualityOptimizationPreset()

# Define search space
search_space = preset.get_search_space()

# Run optimization
best_params = optimizer.optimize(search_space, train_func)
```

### Conversational Interface Example
```python
from src.conversational import ConversationalInterface
from transformers import AutoTokenizer

# Setup interface
tokenizer = AutoTokenizer.from_pretrained("gpt2")
interface = ConversationalInterface(model, tokenizer)

# Multi-turn conversation
responses = interface.multi_turn_chat([
    "What is machine learning?",
    "Can you give me an example?",
    "How does training work?"
])

# Long text generation
long_text = interface.generate_long_response(
    "Tell me about neural networks",
    target_length=2048,
    chunk_size=512
)
```

---

*Last Updated: 2025-01-15 | For implementation details, see source code and inline documentation*