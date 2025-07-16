# Project Structure Documentation

## Overview

This document provides a comprehensive overview of the Mercury-SEDD Diffusion Model project structure, explaining the organization of code, configurations, and resources.

---

## Directory Structure

```
diffusion_model/
├── 📁 src/                          # Source code
│   ├── 📁 config/                   # Configuration management
│   ├── 📁 data/                     # Data loading and processing
│   ├── 📁 models/                   # Model implementations
│   ├── 📁 training/                 # Training loops and optimization
│   ├── 📁 optimization/             # Hyperparameter optimization
│   ├── 📁 tracking/                 # Experiment tracking
│   ├── 📁 evaluation/               # Model evaluation tools
│   ├── 📁 generation/               # Text generation utilities
│   ├── 📁 serving/                  # Model serving and deployment
│   ├── 📄 visualization.py          # Visualization tools
│   ├── 📄 conversational.py         # Chat interface
│   └── 📄 utils.py                  # Shared utilities
├── 📁 tests/                        # Test suites
│   ├── 📁 unit/                     # Unit tests
│   ├── 📁 integration/              # Integration tests
│   └── 📁 fixtures/                 # Test fixtures and data
├── 📁 docs/                         # Documentation
│   ├── 📁 research_papers/          # Research paper summaries
│   ├── 📄 design_document.md        # Architecture design
│   ├── 📄 PROJECT_INDEX.md          # Documentation index
│   └── 📄 API_REFERENCE.md          # API documentation
├── 📁 configs/                      # Configuration files
│   └── 📁 presets/                  # Preset configurations
├── 📁 examples/                     # Usage examples
├── 📁 scripts/                      # Utility scripts
├── 📁 infrastructure/               # Infrastructure as code
│   ├── 📁 kustomize/                # Kubernetes manifests
│   ├── 📁 terraform/                # Terraform configurations
│   └── 📁 docker/                   # Docker configurations
├── 📁 k3s-setup/                    # Kubernetes setup scripts
├── 📁 kustomize/                    # Alternative K8s manifests
├── 📁 aidocs/                       # AI-focused documentation
├── 📄 hermes.py                     # Main CLI interface
├── 📄 train.py                      # Training entry point
├── 📄 generate.py                   # Generation script
├── 📄 setup_env.py                  # Environment setup
├── 📄 pyproject.toml                # Project configuration
├── 📄 requirements.txt              # Python dependencies
├── 📄 CLAUDE.md                     # Project instructions
└── 📄 README.md                     # Main project documentation
```

---

## Core Source Code Organization

### `src/` - Main Source Directory

The source code is organized into logical modules based on functionality:

#### `src/config/` - Configuration Management
Configuration system supporting multiple complexity levels and deployment scenarios.

```
config/
├── 📄 __init__.py                   # Package exports
├── 📄 simplified_config.py          # ⭐ New 3-level config system
├── 📄 mnemosyne_config.py           # Mnemosyne-specific configuration
├── 📄 mnemosyne_config_v2.py        # Enhanced Mnemosyne config
├── 📄 mnemosyne_config_networked.py # Network-aware config
├── 📄 network_config.py             # Network configuration
├── 📄 training_config.py            # Training-specific config
├── 📄 hyperparameters.py            # Hyperparameter definitions
└── 📄 simplified_surprise_config.py # Surprise-based memory config
```

**Key Components**:
- **SimplifiedConfig**: Three-level configuration (model, training, runtime)
- **Preset System**: Debug, research, production, and custom presets
- **Legacy Configs**: Backwards compatibility with existing systems

#### `src/models/` - Model Implementations
Core model architectures and components.

```
models/
├── 📄 __init__.py                   # Model exports
├── 📄 base.py                       # ⭐ Abstract base classes
├── 📄 components.py                 # ⭐ Shared transformer components
├── 📄 refactored_sedd.py           # ⭐ New SEDD implementation
├── 📄 mercury.py                    # Mercury parallel generation
├── 📄 sedd_model.py                 # Original SEDD model
├── 📄 transformer.py               # Legacy transformer
├── 📄 diffusion.py                  # Diffusion utilities
├── 📄 discrete_diffusion.py         # Discrete diffusion implementation
├── 📄 discrete_diffusion_base.py    # Discrete diffusion base classes
├── 📄 mnemosyne_model.py            # Main Mnemosyne model
├── 📄 mnemosyne_memory.py           # Memory mechanisms
├── 📄 mnemosyne_memory_integrated.py # Integrated memory system
├── 📄 simplified_memory.py          # Simplified memory implementation
├── 📄 surprise_policy.py            # Surprise-based learning
├── 📄 sedd_*.py                     # SEDD-specific modules
├── 📄 syntax_aware_masking.py       # Code-aware masking
├── 📄 neurosymbolic_reasoning.py    # Reasoning capabilities
├── 📄 efficiency_optimizations.py   # Performance optimizations
└── 📄 language_plugins.py           # Language-specific plugins
```

**Architecture Highlights**:
- **New Architecture**: `base.py`, `components.py`, `refactored_sedd.py`
- **Legacy Support**: Original implementations maintained for compatibility
- **Specialized Models**: Mnemosyne memory models, Mercury parallel generation
- **Optimization**: Efficiency improvements and language-specific features

#### `src/data/` - Data Loading and Processing
Unified data loading with support for multiple sources.

```
data/
├── 📄 __init__.py                   # Data package exports
├── 📄 base_dataset.py               # Abstract dataset base class
├── 📄 unified_dataset.py            # Unified dataset interface
├── 📄 exercism_dataset.py           # ⭐ Exercism programming problems
├── 📄 exercism_loader_v2.py         # Enhanced Exercism loader
├── 📄 exercism_wrapper.py           # Exercism dataset wrapper
├── 📄 conversation_datasets.py      # Conversational data
├── 📄 text_dataset.py               # General text datasets
└── 📄 dataset.py                    # Legacy dataset interface
```

**Data Sources**:
- **Exercism v2.0**: 26 programming languages, 11,211+ samples
- **Conversation Data**: Multi-turn dialogues
- **Custom Formats**: Support for user-defined data

#### `src/training/` - Training Framework
Comprehensive training system with distributed support.

```
training/
├── 📄 __init__.py                   # Training exports
├── 📄 trainer.py                    # Main training loop
├── 📄 strategies.py                 # Training strategies
├── 📄 metrics.py                    # Training metrics
├── 📄 integrated_metrics.py         # Integrated metric tracking
├── 📄 sampling_quality_metrics.py   # ⭐ Quality evaluation
├── 📄 sedd_mlflow_metrics.py        # ⭐ SEDD-specific MLflow metrics
├── 📄 ray_tune_integration.py       # Ray Tune integration
├── 📄 mnemosyne_training_schedule.py # Mnemosyne training schedules
└── 📄 train_ar_diffusion_adapter.py # AR-to-diffusion training
```

**Training Features**:
- **Distributed Training**: Ray Train integration
- **Comprehensive Metrics**: Quality, diversity, perplexity evaluation
- **MLflow Integration**: Experiment tracking and model registry
- **Flexible Strategies**: Multiple training approaches

#### `src/optimization/` - Hyperparameter Optimization
Advanced optimization with multiple strategies.

```
optimization/
├── 📄 hyperparams.py                # Main optimization interface
├── 📄 advanced_optimizers.py        # Advanced optimization algorithms
├── 📄 integration.py                # End-to-end optimization
└── 📁 presets/                      # Optimization presets
    ├── 📄 __init__.py               # Preset exports
    ├── 📄 quality.py                # Quality-focused optimization
    ├── 📄 performance.py            # Performance optimization
    ├── 📄 f1_quality.py             # F1-score optimization
    └── 📄 unified.py                # Unified optimization strategy
```

**Optimization Strategies**:
- **Bayesian Optimization**: Efficient parameter search
- **Particle Swarm Optimization (PSO)**: Population-based optimization
- **Differential Evolution**: Evolutionary optimization
- **Grid/Random Search**: Baseline methods

#### Additional Modules

##### `src/tracking/` - Experiment Tracking
```
tracking/
└── 📄 mlflow_enhanced.py            # Enhanced MLflow integration
```

##### `src/evaluation/` - Model Evaluation
```
evaluation/
└── 📄 benchmark_suite.py            # Comprehensive benchmarking
```

##### `src/generation/` - Text Generation
```
generation/
├── 📄 generation_api.py             # Generation API
└── 📄 text_generation.py            # Text generation utilities
```

##### `src/serving/` - Model Serving
```
serving/
└── 📄 mnemosyne_serve.py            # Mnemosyne model serving
```

---

## Configuration Management

### Configuration Hierarchy

The project uses a three-level configuration system:

1. **Model Config**: Architecture parameters (vocab_size, layers, heads)
2. **Training Config**: Training parameters (learning_rate, batch_size, epochs)
3. **Runtime Config**: Environment settings (device, logging, checkpoints)

### Configuration Presets

Located in `configs/presets/`:

```
presets/
├── 📄 debug.yaml                    # Fast iteration, minimal resources
├── 📄 research.yaml                 # Balanced experimentation
├── 📄 production.yaml               # Optimized deployment
└── 📄 custom.yaml                   # User-defined settings
```

### Usage Examples

```python
# Load preset configuration
from src.config.simplified_config import SimplifiedConfig
config = SimplifiedConfig.from_preset("research")

# Custom configuration
config = SimplifiedConfig(
    model=ModelConfig(embed_dim=768, num_layers=12),
    training=TrainingConfig(learning_rate=1e-4, batch_size=8),
    runtime=RuntimeConfig(device="cuda", mixed_precision=True)
)
```

---

## Testing Architecture

### Test Organization

```
tests/
├── 📄 conftest.py                   # Shared fixtures
├── 📄 pytest.ini                    # Test configuration
├── 📁 unit/                         # Unit tests
│   ├── 📄 test_models.py            # Model tests
│   ├── 📄 test_training.py          # Training tests
│   ├── 📄 test_config.py            # Configuration tests
│   ├── 📄 test_data.py              # Data loading tests
│   ├── 📄 test_conversational.py    # Chat interface tests
│   ├── 📄 test_visualization.py     # Visualization tests
│   └── 📄 test_dry_refactored.py    # DRY architecture tests
├── 📁 integration/                  # Integration tests
│   ├── 📄 test_training_pipeline.py # Full training tests
│   ├── 📄 test_optimization.py      # Optimization tests
│   └── 📄 test_deployment.py        # Deployment tests
└── 📁 fixtures/                     # Test data and fixtures
    ├── 📄 sample_data.py            # Sample datasets
    ├── 📄 mock_models.py            # Mock model implementations
    └── 📄 test_configs.py           # Test configurations
```

### Test Categories

- **Unit Tests**: Individual component testing
- **Integration Tests**: Full workflow testing
- **Property Tests**: Hypothesis-based testing
- **Performance Tests**: Benchmarking and profiling

---

## Documentation Structure

### Documentation Categories

```
docs/
├── 📄 PROJECT_INDEX.md              # ⭐ Master documentation index
├── 📄 API_REFERENCE.md              # ⭐ Comprehensive API docs
├── 📄 PROJECT_STRUCTURE.md          # ⭐ This document
├── 📄 design_document.md            # System architecture
├── 📄 mercury_sedd_integration_plan.md # Integration strategy
├── 📄 mercury_sedd_technical_notes.md # Implementation details
├── 📄 ray_distributed_setup.md      # Distributed training
├── 📄 monitoring_and_visualization_plan.md # Monitoring strategy
├── 📄 training_schedule_adaptations.md # Training schedules
├── 📄 hyperparameter_configurations.md # Hyperparameter guides
├── 📄 sedd_implementation_analysis.md # SEDD analysis
├── 📄 papers_implemented.md         # Implementation status
└── 📄 session-notes-*.md            # Development notes
```

### Research Papers

```
docs/
├── 📄 Mercury_Ultra-Fast_Language_Models_Based_on_Diffusion.md
├── 📄 Discrete_Diffusion_Modeling_by_Estimating_the_Ratios_of_the_Data_Distribution.md
├── 📄 Titans_Learning_to_Memorize_at_Test_Time.md
├── 📄 LLaDA_Large_Language_Diffusion_Models.md
├── 📄 DeepSeek-V2_A_Strong_Economical_and_Efficient_Mixture-of-Experts_Language_Model.md
├── 📄 Improving_Rule-based_Reasoning_in_LLMs_using_Neurosymbolic_Representations.md
└── 📄 Scaling_up_Test-Time_Compute_with_Latent_Reasoning.md
```

---

## Infrastructure and Deployment

### Infrastructure as Code

```
infrastructure/
├── 📁 kustomize/                    # Kubernetes manifests
│   ├── 📁 base/                     # Base configurations
│   ├── 📁 overlays/                 # Environment-specific overlays
│   │   ├── 📁 dev/                  # Development environment
│   │   ├── 📁 staging/              # Staging environment
│   │   └── 📁 production/           # Production environment
│   └── 📄 kustomization.yaml        # Root kustomization
├── 📁 terraform/                    # Terraform configurations
│   ├── 📄 main.tf                   # Main infrastructure
│   ├── 📄 variables.tf              # Variable definitions
│   ├── 📄 outputs.tf                # Output definitions
│   └── 📁 modules/                  # Reusable modules
└── 📁 docker/                       # Docker configurations
    ├── 📄 Dockerfile                # Main application image
    ├── 📄 Dockerfile.gpu             # GPU-enabled image
    └── 📁 scripts/                   # Build scripts
```

### Kubernetes Setup

```
k3s-setup/
├── 📄 CURRENT_STATUS.md             # Infrastructure status
├── 📄 setup-k3s.sh                  # K3s installation script
├── 📄 setup-nvidia.sh               # NVIDIA GPU setup
├── 📄 setup-monitoring.sh           # Monitoring stack setup
└── 📁 manifests/                    # Additional K8s manifests
```

---

## Scripts and Utilities

### Utility Scripts

```
scripts/
├── 📄 setup_networking.py           # Network configuration
├── 📄 deploy-ray-cluster.sh         # Ray cluster deployment
├── 📄 cleanup-ray-cluster.sh        # Ray cluster cleanup
├── 📄 kaniko-build.sh               # Container builds
├── 📄 monitor.py                    # Training monitoring
├── 📄 debug_ray_env.py              # Ray environment debugging
└── 📁 data/                         # Data processing scripts
```

### Entry Points

```
📄 hermes.py                         # ⭐ Main CLI interface
📄 train.py                          # Training entry point
📄 generate.py                       # Generation script
📄 conversational_demo.py            # Chat interface demo
📄 visualization_demo.py             # Visualization demo
📄 quickstart.py                     # Quick start demo
└── 📄 setup_env.py                  # Environment setup
```

---

## Development Workflow

### 1. Environment Setup
```bash
# One-time setup
python setup_env.py

# Activate environment
source .venv/bin/activate  # Unix/macOS
.venv\Scripts\activate     # Windows
```

### 2. Configuration
```bash
# Use preset configuration
python hermes.py utils setup-config --preset research

# Or edit configs manually
configs/presets/custom.yaml
```

### 3. Development
```bash
# Run tests
python -m pytest tests/ -v

# Code formatting
python -m black src/ tests/

# Linting
python -m flake8 src/ tests/
```

### 4. Training
```bash
# Optimize hyperparameters
python hermes.py optimize quality --strategy bayesian --trials 20

# Train model
python hermes.py train from-config quality_results/optimization_results.json

# Or direct training
python train.py
```

### 5. Evaluation
```bash
# Generate samples
python hermes.py demo generate --prompt "def hello():" --length 100

# Visualize diffusion
python hermes.py demo visualize --prompt "Machine learning" --steps 25
```

---

## Code Quality Standards

### Architecture Principles

1. **DRY (Don't Repeat Yourself)**: Shared components in `src/models/components.py`
2. **SOLID Principles**: Base classes and interfaces in `src/models/base.py`
3. **Test-Driven Development**: Comprehensive test coverage
4. **Configuration Management**: Centralized, hierarchical configuration
5. **Documentation**: Inline documentation and comprehensive guides

### Code Organization Rules

- **Single Responsibility**: Each module has a clear, focused purpose
- **Dependency Injection**: Configuration and dependencies injected
- **Interface Segregation**: Clean interfaces and protocols
- **Error Handling**: Comprehensive error handling and logging
- **Performance**: Optimized for both development and production

### Quality Assurance

- **Pre-commit Hooks**: Automated formatting and linting
- **Continuous Testing**: Automated test execution
- **Code Coverage**: Minimum 80% test coverage
- **Documentation**: All public APIs documented
- **Type Hints**: Full type annotation coverage

---

## Migration and Compatibility

### Legacy Support

The project maintains backward compatibility while introducing new architecture:

- **Legacy Models**: Original implementations preserved
- **Configuration Migration**: Automatic migration from old to new config format
- **API Compatibility**: Wrapper functions for legacy API access
- **Gradual Migration**: Step-by-step migration path documented

### New Architecture Benefits

- **Reduced Code Duplication**: Shared components reduce maintenance
- **Improved Testing**: Better test coverage and maintainability
- **Enhanced Performance**: Optimized implementations
- **Better Documentation**: Comprehensive API documentation
- **Easier Extension**: Clear interfaces for adding new features

---

*This structure documentation is maintained as the project evolves. For the latest updates, see git history and CLAUDE.md project instructions.*
