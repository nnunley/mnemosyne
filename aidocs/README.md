# AI Documentation Index

This directory contains documentation optimized for LLM consumption, providing comprehensive guides for the Mercury-SEDD diffusion model project.

## Documentation Structure

### 🏗️ Project Overview
- **[project_overview.md](project_overview.md)** - High-level architecture and design decisions
- **[codebase_structure.md](codebase_structure.md)** - Directory layout and module organization
- **[key_concepts.md](key_concepts.md)** - Diffusion models, Mercury, SEDD explained

### 📚 Research Papers
- **[papers_summary.md](papers_summary.md)** - Consolidated summary of Mercury and SEDD papers
- **[diffucoder_paper_summary.md](../docs/diffucoder_paper_summary.md)** - DiffuCoder: masked diffusion for code generation
- Original papers in `../docs/`:
  - Mercury: Ultra-Fast Language Models Based on Diffusion
  - SEDD: Discrete Diffusion Modeling by Estimating Ratios
  - DiffuCoder: Understanding and Improving Masked Diffusion Models for Code Generation

### 🔧 Implementation Guides
- **[mercury_sedd_integration.md](mercury_sedd_integration.md)** - How Mercury and SEDD work together
- **[api_reference.md](api_reference.md)** - Complete API documentation for all modules
- **[configuration_guide.md](configuration_guide.md)** - Config classes and parameters

### 🚀 Distributed Training (Ray)
- **[ray_integration_guide.md](ray_integration_guide.md)** - Using Ray with the diffusion model
- **[ray_core_basics.md](ray_core_basics.md)** - Ray fundamentals
- **[ray_train_overview.md](ray_train_overview.md)** - Distributed training concepts
- **[ray_train_pytorch.md](ray_train_pytorch.md)** - PyTorch-specific guide
- **[ray_tune_overview.md](ray_tune_overview.md)** - Hyperparameter optimization
- **[ray_serve_overview.md](ray_serve_overview.md)** - Model deployment

### 💡 Examples
- **[ray_train_fashion_mnist_example.md](ray_train_fashion_mnist_example.md)** - Complete Fashion MNIST example
- **[ray_tune_pytorch_example.md](ray_tune_pytorch_example.md)** - CIFAR-10 hyperparameter tuning
- **[diffusion_training_example.md](diffusion_training_example.md)** - Training Mercury model with Ray

### 🛠️ Development Guides
- **[development_workflow.md](development_workflow.md)** - TDD practices and contribution guide
- **[testing_guide.md](testing_guide.md)** - Running and writing tests
- **[debugging_guide.md](debugging_guide.md)** - Common issues and solutions
- **[monitoring_and_visualization_plan.md](../docs/monitoring_and_visualization_plan.md)** - TensorBoard, W&B, and Ray monitoring
- **[implementation_roadmap.md](../docs/implementation_roadmap.md)** - Week-by-week implementation plan
- **[quick_reference.md](../docs/quick_reference.md)** - Essential commands and configurations

## Quick Start Paths

### For Understanding the Project
1. Read [project_overview.md](project_overview.md)
2. Review [key_concepts.md](key_concepts.md)
3. Study [papers_summary.md](papers_summary.md)

### For Implementation
1. Start with [mercury_sedd_integration.md](mercury_sedd_integration.md)
2. Reference [api_reference.md](api_reference.md)
3. Follow [configuration_guide.md](configuration_guide.md)

### For Distributed Training
1. Learn [ray_core_basics.md](ray_core_basics.md)
2. Understand [ray_integration_guide.md](ray_integration_guide.md)
3. Try [diffusion_training_example.md](diffusion_training_example.md)

## Key Commands Reference

```bash
# Local training
python train.py --config configs/small_model.yaml

# Distributed training with Ray
ray submit cluster.yaml train.py --num-gpus=2

# Hyperparameter optimization
python optimize.py --preset quality --search-strategy bayesian

# Generate text
python generate.py --model checkpoints/best_model.pt --prompt "The future of AI"
```

## Environment Variables

- `CUDA_VISIBLE_DEVICES` - GPU selection
- `RAY_ADDRESS` - Ray cluster address
- `WANDB_API_KEY` - Weights & Biases tracking
- `DIFFUSION_MODEL_CACHE` - Cache directory for datasets

## Dependencies

Core requirements:
- Python 3.8+
- PyTorch 2.0+
- Ray 2.9+
- Transformers 4.30+

See `requirements.txt` for complete list.

## Contributing

See [development_workflow.md](development_workflow.md) for contribution guidelines following TDD principles.
