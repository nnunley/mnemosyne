# Codebase Structure Guide

## Directory Overview

```
diffusion_model/
├── src/                    # Source code
├── tests/                  # Test suite
├── docs/                   # Project documentation
├── aidocs/                # AI/LLM-optimized documentation
├── configs/               # Configuration files
├── scripts/               # Utility scripts
├── checkpoints/           # Model checkpoints (gitignored)
├── data/                  # Datasets (gitignored)
├── logs/                  # Training logs (gitignored)
└── ray_config/           # Ray cluster configurations
```

## Source Code Structure

### src/models/

Core model implementations combining Mercury and SEDD innovations.

```
models/
├── __init__.py
├── mercury.py         # Main MercuryModel class
├── transformer.py     # Transformer with time conditioning
├── diffusion.py       # Noise schedules and transition matrices
└── losses.py         # Score entropy loss implementation
```

**Key Classes**:
- `MercuryModel`: Main model combining all components
- `MercuryTransformer`: Transformer backbone with parallel generation
- `NoiseSchedule`: Implements Q_uniform and Q_absorb transitions
- `ScoreEntropyLoss`: SEDD's loss function

### src/training/

Training infrastructure with distributed support.

```
training/
├── __init__.py
├── trainer.py         # MercuryTrainer class
├── dataset.py        # Data loading and preprocessing
├── distributed.py    # Ray Train integration
└── utils.py         # Training utilities
```

**Key Components**:
- `MercuryTrainer`: Handles training loop, checkpointing, logging
- `CodeDataset`: Efficient data loading for code/text
- `DistributedTrainer`: Ray-based multi-GPU training
- Training utilities: learning rate scheduling, gradient clipping

### src/optimization/

Hyperparameter optimization framework.

```
optimization/
├── __init__.py
├── hyperparams.py    # HyperparameterOptimizer class
├── integration.py    # End-to-end optimization
├── objectives.py     # Objective functions
├── strategies.py     # Search strategies
├── constraints.py    # Resource constraints
├── visualization.py  # Results visualization
└── presets/         # Pre-configured strategies
    ├── __init__.py
    ├── quality.py    # Quality-focused preset
    ├── performance.py # Speed-focused preset
    ├── balanced.py   # Balanced preset
    └── m2_optimized.py # M2 hardware specific
```

**Key Features**:
- Multiple search strategies (grid, random, Bayesian, evolutionary)
- Constraint-based optimization
- Pre-configured presets for common use cases
- Integration with Ray Tune

### src/inference/

Generation and deployment modules.

```
inference/
├── __init__.py
├── sampler.py       # Sampling algorithms
├── generate.py      # Text generation interface
├── infilling.py     # Arbitrary position infilling
└── serve.py        # Ray Serve deployment
```

**Sampling Methods**:
- Standard diffusion sampling
- Tweedie τ-leaping (SEDD optimal)
- DDIM-style accelerated sampling
- Conditional generation

### src/config.py

Centralized configuration management.

```python
# Configuration classes
ModelConfig      # Model architecture parameters
TrainingConfig   # Training hyperparameters
DatasetConfig    # Data processing settings
OptimizationConfig # Hyperparameter search settings
```

### src/utils.py

Shared utilities following DRY principles.

```python
# Utility classes
ComponentValidator    # Validation utilities
DeviceManager        # Device management
TensorUtils         # Tensor operations
FileUtils           # File I/O helpers
ModelUtils          # Model helpers
IntelligentTextChunker # Smart text chunking
ConversationalContext  # Context management
```

## Test Structure

Comprehensive test suite following TDD principles.

```
tests/
├── conftest.py           # Shared fixtures
├── unit/                # Unit tests
│   ├── test_mercury_model.py
│   ├── test_transformer.py
│   ├── test_diffusion.py
│   ├── test_losses.py
│   ├── test_trainer.py
│   ├── test_optimization.py
│   └── ...
├── integration/         # Integration tests
│   ├── test_training_pipeline.py
│   ├── test_generation.py
│   └── test_distributed.py
├── property/           # Property-based tests
│   ├── test_diffusion_properties.py
│   └── test_convergence.py
└── performance/        # Performance tests
    ├── test_speed_benchmarks.py
    └── test_memory_usage.py
```

**Test Fixtures** (in conftest.py):
- `model_config`: Standard configurations
- `mercury_model`: Pre-initialized models
- `sample_tokens`: Test data
- `assert_tensor`: Tensor validation utilities

## Documentation Structure

### docs/

Project and research documentation.

```
docs/
├── design_document.md    # Overall architecture
├── mercury_sedd_integration_plan.md
├── mercury_sedd_technical_notes.md
├── ray_distributed_setup.md
├── Mercury_*.pdf        # Research papers
└── Discrete_*.pdf
```

### aidocs/

AI/LLM-optimized documentation.

```
aidocs/
├── README.md            # Documentation index
├── project_overview.md  # High-level summary
├── key_concepts.md      # Core concepts explained
├── papers_summary.md    # Research paper summary
├── api_reference.md     # Complete API docs
├── configuration_guide.md
├── mercury_sedd_integration.md
├── codebase_structure.md # This file
├── ray_*.md            # Ray documentation
├── mercury_paper_mathjax.md  # Paper with proper math
└── sedd_paper_mathjax.md
```

## Configuration Files

### Root Configuration

```
├── pyproject.toml      # Project metadata and dependencies
├── requirements.txt    # Python dependencies
├── pytest.ini         # Test configuration
├── .gitignore        # Git ignore rules
├── .pre-commit-config.yaml # Code quality hooks
└── mise.toml         # Development environment
```

### configs/

Model and training configurations.

```
configs/
├── small_model.yaml   # Small model config
├── medium_model.yaml  # Medium model config
├── large_model.yaml   # Large model config
├── quality_focused.yaml
├── speed_focused.yaml
└── distributed_training.yaml
```

### ray_config/

Ray cluster and distributed training configs.

```
ray_config/
├── cluster.yaml      # Cluster setup
├── tune_config.py    # Hyperparameter tuning
└── train_config.py   # Distributed training
```

## Scripts and Tools

### Training Scripts

```
├── train.py          # Main training script
├── train_distributed.py # Ray distributed training
├── optimize.py       # Hyperparameter optimization
└── train_optimized.py # Train with best params
```

### Generation Scripts

```
├── generate.py       # Text generation
├── hermes.py        # Advanced generation CLI
└── interactive_demo.py # Interactive demo
```

### Utility Scripts

```
scripts/
├── setup_environment.sh  # Environment setup
├── download_data.py     # Dataset download
├── convert_checkpoint.py # Checkpoint conversion
└── benchmark.py        # Performance benchmarking
```

## Key Design Patterns

### 1. Configuration-Driven

All components use centralized configs:
```python
config = ModelConfig()
model = MercuryModel(config)
trainer = MercuryTrainer(model, TrainingConfig())
```

### 2. Modular Architecture

Clear separation of concerns:
- Models: Architecture only
- Training: Training logic only
- Optimization: Search strategies only
- Inference: Generation only

### 3. Shared Utilities

DRY principle through shared code:
- Common fixtures in tests
- Validation utilities
- Device management
- File operations

### 4. Extensibility

Easy to add new components:
- New transition matrices in `diffusion.py`
- New loss functions in `losses.py`
- New search strategies in `strategies.py`
- New presets in `presets/`

## Development Workflow

### 1. Understanding the Code

Start with:
1. Read `aidocs/project_overview.md`
2. Review `src/config.py` for parameters
3. Examine `src/models/mercury.py` for architecture
4. Check tests for usage examples

### 2. Making Changes

Follow TDD:
1. Write test first
2. Implement minimal code
3. Refactor for quality
4. Update documentation

### 3. Running Tests

```bash
# Run all tests
pytest

# Run specific module
pytest tests/unit/test_mercury_model.py

# Run with coverage
pytest --cov=src

# Run performance tests
pytest tests/performance/ -v
```

### 4. Training Models

```bash
# Local training
python train.py --config configs/small_model.yaml

# Distributed training
ray submit ray_config/cluster.yaml train_distributed.py

# Hyperparameter optimization
python optimize.py --preset quality --num-trials 100
```

This structure supports the project's goals of combining Mercury's speed with SEDD's quality while maintaining clean, testable, and extensible code.
