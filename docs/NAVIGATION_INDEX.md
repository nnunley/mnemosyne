# Navigation Index

## Quick Navigation Links

### 🎯 Getting Started
- [README.md](../README.md) - Main project overview
- [Quick Start Guide](#quick-start-workflow) - 5-minute setup
- [Configuration Presets](#configuration-presets) - Ready-to-use configs
- [Example Usage](#example-usage) - Common patterns

### 📋 Documentation
- [PROJECT_INDEX.md](PROJECT_INDEX.md) - Master documentation index
- [API_REFERENCE.md](API_REFERENCE.md) - Complete API documentation
- [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) - Codebase organization

### 🔧 Development
- [New Architecture](#new-architecture) - Modern shared components
- [Testing Guide](#testing-guide) - Running and writing tests
- [Configuration System](#configuration-system) - 3-level config explained
- [Contributing Guidelines](#contributing-guidelines) - Development standards

### 🚀 Deployment
- [Kubernetes Setup](#kubernetes-deployment) - Production deployment
- [Ray Distributed Training](#distributed-training) - Multi-node training
- [Monitoring & Tracking](#monitoring-setup) - MLflow, Aim, Grafana

---

## Quick Start Workflow

### 1. Environment Setup (2 minutes)
```bash
# Clone and setup environment
git clone <repository>
cd diffusion_model
python setup_env.py
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
```

### 2. Quick Demo (3 minutes)
```bash
# Test basic functionality
python quickstart.py

# Interactive CLI demo
python hermes.py demo generate --prompt "def hello_world():" --length 50
```

### 3. Full Training (30 minutes)
```bash
# Optimize hyperparameters
python hermes.py optimize quality --strategy bayesian --trials 20

# Train with optimized settings
python hermes.py train from-config quality_results/optimization_results.json
```

**Next Steps**: See [Training Guide](ray_distributed_setup.md) for distributed training

---

## New Architecture

### Configuration System
📁 **Location**: `src/config/simplified_config.py`

**3-Level Configuration**:
1. **ModelConfig**: Architecture parameters (embed_dim, num_layers, etc.)
2. **TrainingConfig**: Training parameters (learning_rate, batch_size, etc.)
3. **RuntimeConfig**: Environment settings (device, logging, etc.)

```python
# Quick preset usage
config = SimplifiedConfig.from_preset("research")

# Custom configuration
config = SimplifiedConfig(
    model=ModelConfig(embed_dim=768),
    training=TrainingConfig(learning_rate=1e-4),
    runtime=RuntimeConfig(device="cuda")
)
```

### Shared Components
📁 **Location**: `src/models/components.py`

**Reusable Building Blocks**:
- `RotaryPositionalEmbedding`: RoPE embeddings
- `MultiHeadAttention`: Flash attention support
- `FeedForward`: MLP layers with optimizations
- `TransformerBlock`: Complete transformer layer
- `TransformerStack`: Multi-layer transformer

### Base Classes
📁 **Location**: `src/models/base.py`

**Abstract Interfaces**:
- `DiffusionModel` (Protocol): Common diffusion interface
- `BaseDiffusionModel`: Shared diffusion functionality
- `NoiseSchedule`: Abstract noise scheduling
- `SamplingMethod`: Sampling algorithm interface

### Refactored Models
📁 **Location**: `src/models/refactored_sedd.py`

**Modern Implementation**:
```python
from src.models.refactored_sedd import create_sedd_model
model = create_sedd_model(config)  # Uses new architecture
```

**Benefits**:
- ✅ Reduced code duplication
- ✅ Better testing coverage
- ✅ Easier maintenance
- ✅ Cleaner interfaces

---

## Configuration Presets

### Available Presets
📁 **Location**: `configs/presets/`

| Preset | Purpose | Parameters | Use Case |
|--------|---------|------------|----------|
| `debug` | Fast iteration | Small model, few epochs | Development/debugging |
| `research` | Balanced experiments | Medium model, reasonable epochs | Research/experimentation |
| `production` | Optimized deployment | Large model, full training | Production deployment |
| `custom` | User-defined | Fully customizable | Specific requirements |

### Usage Examples

```python
# Research preset (recommended for experiments)
config = SimplifiedConfig.from_preset("research")

# Debug preset (fast iteration)
config = SimplifiedConfig.from_preset("debug")

# Production preset (full training)
config = SimplifiedConfig.from_preset("production")

# Load from file
config = SimplifiedConfig.from_yaml("configs/presets/custom.yaml")
```

### Customization
```python
# Start with preset, then customize
config = SimplifiedConfig.from_preset("research")
config.model.embed_dim = 1024  # Increase model size
config.training.learning_rate = 5e-5  # Adjust learning rate
config.runtime.device = "cuda"  # Force GPU usage
```

---

## Testing Guide

### Test Structure
📁 **Location**: `tests/`

```
tests/
├── unit/           # Component-level tests
├── integration/    # End-to-end tests
└── fixtures/       # Test data and mocks
```

### Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test categories
python -m pytest tests/unit/ -v                    # Unit tests
python -m pytest tests/integration/ -v             # Integration tests
python -m pytest tests/unit/test_config.py -v      # Configuration tests

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html

# Run performance tests
python -m pytest tests/ -m "performance" -v
```

### Writing Tests

```python
# Example test structure
def test_simplified_config_presets():
    """Test that all presets load successfully."""
    for preset in ["debug", "research", "production", "custom"]:
        config = SimplifiedConfig.from_preset(preset)
        assert config.model.vocab_size > 0
        assert config.training.learning_rate > 0
```

**Guidelines**:
- Use fixtures in `tests/fixtures/` for common test data
- Follow TDD methodology (Red-Green-Refactor)
- Test both happy path and error conditions
- Include integration tests for critical workflows

---

## Example Usage

### Basic Training
```python
from src.config.simplified_config import SimplifiedConfig
from src.models.refactored_sedd import create_sedd_model
from src.training.trainer import MercuryTrainer
from src.data.exercism_dataset import ExercismDataset

# Setup
config = SimplifiedConfig.from_preset("research")
model = create_sedd_model(config)
dataset = ExercismDataset(max_samples=1000)

# Train
trainer = MercuryTrainer(model, config.training, dataset)
results = trainer.train()
```

### Generation
```python
# Generate samples
samples = model.sample(
    shape=(4, 32),  # batch_size=4, seq_len=32
    num_steps=50,
    temperature=0.8
)

# Decode with tokenizer
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")
for sample in samples:
    text = tokenizer.decode(sample, skip_special_tokens=True)
    print(text)
```

### Hyperparameter Optimization
```python
from src.optimization.hyperparams import HyperparameterOptimizer

# Setup optimization
optimizer = HyperparameterOptimizer(
    strategy="bayesian",
    n_trials=50,
    objective="loss"
)

# Define search space
search_space = {
    "learning_rate": (1e-5, 1e-3),
    "batch_size": [4, 8, 16],
    "embed_dim": [512, 768, 1024]
}

# Run optimization
best_params = optimizer.optimize(search_space, train_func)
```

### Conversational Interface
```python
from src.conversational import ConversationalInterface

# Setup interface
interface = ConversationalInterface(model, tokenizer)

# Multi-turn conversation
responses = interface.multi_turn_chat([
    "What is machine learning?",
    "Can you give me an example?",
    "How does training work?"
])

# Long text generation
long_text = interface.generate_long_response(
    "Explain neural networks in detail",
    target_length=2048,
    chunk_size=512
)
```

---

## Kubernetes Deployment

### Infrastructure Setup
📁 **Location**: `infrastructure/kustomize/`

```bash
# Deploy base infrastructure
kubectl apply -k infrastructure/kustomize/base

# Deploy development environment
kubectl apply -k infrastructure/kustomize/overlays/dev

# Deploy production environment
kubectl apply -k infrastructure/kustomize/overlays/production
```

### Ray Cluster
📁 **Location**: `k3s-setup/`, `scripts/`

```bash
# Deploy Ray cluster
./scripts/deploy-ray-cluster.sh

# Check cluster status
kubectl get raycluster -n ray-cluster

# Access Ray dashboard
kubectl port-forward svc/sedd-ray-head-service 8265:8265 -n ray-cluster
```

### Monitoring Stack
```bash
# Access monitoring services
kubectl port-forward svc/grafana 3000:3000 -n monitoring      # Grafana
kubectl port-forward svc/mlflow-server 5000:5000 -n mlflow    # MLflow
kubectl port-forward svc/aim-server 43800:43800 -n aim-tracking  # Aim
```

**Next Steps**: See [Kubernetes Setup Guide](../k3s-setup/CURRENT_STATUS.md)

---

## Distributed Training

### Ray Train Integration
📁 **Location**: `src/training/ray_tune_integration.py`

```python
from ray.train.torch import TorchTrainer
from ray.train import ScalingConfig

# Setup distributed training
trainer = TorchTrainer(
    train_func,
    scaling_config=ScalingConfig(
        num_workers=2,
        use_gpu=True,
        resources_per_worker={"GPU": 1}
    )
)

# Run training
results = trainer.fit()
```

### Multi-Node Setup
```bash
# Start Ray cluster
ray start --head --port=6379

# Connect worker nodes
ray start --address="head_node_ip:6379"

# Submit training job
python scripts/distributed_train.py --num-workers 4 --gpus-per-worker 1
```

**Reference**: [Ray Distributed Setup Guide](ray_distributed_setup.md)

---

## Monitoring Setup

### Experiment Tracking

**MLflow** (Complete ML lifecycle):
- Experiment tracking and comparison
- Model registry and versioning
- Artifact storage and management
- **Access**: http://localhost:5000

**Aim** (Real-time visualization):
- Beautiful experiment dashboards
- Real-time metric tracking
- Interactive visualizations
- **Access**: http://localhost:43800

**Weights & Biases** (Cloud-based):
- Advanced experiment tracking
- Hyperparameter sweeps
- Model comparison tools
- **Setup**: `wandb login` + API key

### Infrastructure Monitoring

**Grafana** (Dashboards):
- Ray cluster metrics
- GPU utilization tracking
- Training performance monitoring
- **Access**: http://localhost:3000

**Prometheus** (Metrics collection):
- Time-series metric storage
- Service discovery
- Alerting rules
- **Access**: http://localhost:9090

### Usage Example
```python
import mlflow
import aim

# MLflow tracking
with mlflow.start_run():
    mlflow.log_param("learning_rate", 1e-4)
    mlflow.log_metric("loss", loss_value)
    mlflow.pytorch.log_model(model, "model")

# Aim tracking
run = aim.Run()
run["hparams"] = {"lr": 1e-4, "batch_size": 8}
run.track(loss_value, name="loss", step=step)
```

---

## Contributing Guidelines

### Development Standards

**Code Quality**:
- Follow PEP 8 style guidelines
- Use type hints for all functions
- Write comprehensive docstrings
- Maintain test coverage >80%

**Testing**:
- Write tests before implementation (TDD)
- Include unit and integration tests
- Use fixtures for common test data
- Test error conditions and edge cases

**Documentation**:
- Update API documentation for public interfaces
- Include usage examples in docstrings
- Update this navigation index for new features
- Maintain project structure documentation

### Development Workflow

1. **Setup Development Environment**
   ```bash
   python setup_env.py
   pre-commit install
   ```

2. **Create Feature Branch**
   ```bash
   git checkout -b feature/new-feature
   ```

3. **Develop with TDD**
   ```bash
   # Write test first
   python -m pytest tests/unit/test_new_feature.py -v

   # Implement feature
   # Run tests again
   ```

4. **Code Quality Checks**
   ```bash
   python -m black src/ tests/
   python -m flake8 src/ tests/
   python -m pytest tests/ --cov=src
   ```

5. **Documentation Updates**
   - Update API documentation if needed
   - Add usage examples
   - Update this navigation index

6. **Submit Pull Request**
   - Include comprehensive description
   - Link to related issues
   - Ensure all tests pass

### Architecture Guidelines

**DRY Principles**:
- Use shared components in `src/models/components.py`
- Centralize configuration in `src/config/`
- Reuse test fixtures in `tests/fixtures/`

**SOLID Principles**:
- Single responsibility for each class/function
- Use protocols and abstract base classes
- Dependency injection for configuration
- Interface segregation for clean APIs

**Performance**:
- Optimize for both development and production
- Use appropriate device detection
- Implement efficient caching strategies
- Profile critical code paths

---

## Cross-References

### Related Files
- [PROJECT_INDEX.md](PROJECT_INDEX.md) - Complete documentation catalog
- [API_REFERENCE.md](API_REFERENCE.md) - Detailed API documentation
- [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) - Codebase organization
- [design_document.md](design_document.md) - System architecture
- [mercury_sedd_integration_plan.md](mercury_sedd_integration_plan.md) - Integration strategy

### Key Source Files
- `src/config/simplified_config.py` - Configuration system
- `src/models/base.py` - Abstract base classes
- `src/models/components.py` - Shared components
- `src/models/refactored_sedd.py` - Modern SEDD implementation
- `src/training/trainer.py` - Training framework
- `src/optimization/hyperparams.py` - Hyperparameter optimization

### Example Files
- `examples/use_new_architecture.py` - New architecture demo
- `tests/unit/test_dry_refactored.py` - DRY architecture examples
- `conversational_demo.py` - Interactive chat demo
- `visualization_demo.py` - Diffusion visualization demo

---

*This navigation index is maintained alongside the project documentation. For the latest updates, see git history and individual documentation files.*
