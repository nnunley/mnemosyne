# Diffusion Model Project

## Project Overview

This project implements a state-of-the-art diffusion-based language model combining:
- **Mercury**: Ultra-fast parallel token generation (1000+ tokens/sec)
- **SEDD**: Score entropy loss for GPT-2 level quality
- **Ray**: Distributed training across Mac M2 + Linux GPU workstation

Expected outcome: 25-75% perplexity reduction with 100-500+ tokens/sec generation speed.

## Research Papers

### 1. Mercury: Ultra-Fast Language Models Based on Diffusion
- **File**: `docs/Mercury_Ultra-Fast_Language_Models_Based_on_Diffusion.pdf`
- **Markdown**: `docs/Mercury_Ultra-Fast_Language_Models_Based_on_Diffusion.md`
- **Authors**: Samar Khanna, Siddhant Kharbanda, Shufan Li, Harshit Varma, Eric Wang, Sawyer Birnbaum, Ziyang Luo, Yanis Miraoui, Akash Palrecha, Stefano Ermon, Aditya Grover, Volodymyr Kuleshov
- **Organization**: Inception Labs
- **ArXiv**: arXiv:2506.17298v1
- **Key Contributions**:
  - Parallel token generation architecture
  - 1000+ tokens/sec on H100 GPUs
  - Coarse-to-fine generation approach

### 2. Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution
- **File**: `docs/Discrete_Diffusion_Modeling_by_Estimating_the_Ratios_of_the_Data_Distribution.pdf`
- **Markdown**: `docs/Discrete_Diffusion_Modeling_by_Estimating_the_Ratios_of_the_Data_Distribution.md`
- **Authors**: Aaron Lou, Chenlin Meng, Stefano Ermon
- **Organization**: Stanford University, Pika Labs
- **ArXiv**: arXiv:2310.16834v3
- **URL**: https://arxiv.org/abs/2310.16834
- **Code**: https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
- **Key Contributions**:
  - Score entropy loss for discrete diffusion
  - Discrete Tweedie's theorem for optimal sampling
  - Beats GPT-2 on perplexity benchmarks
  - Arbitrary position infilling without special training

## Development Plan

### Integration Strategy
- **Plan**: `docs/mercury_sedd_integration_plan.md`
- **Technical Notes**: `docs/mercury_sedd_technical_notes.md`
- **Design Document**: `docs/design_document.md`
- **Ray Setup**: `docs/ray_distributed_setup.md`

### Implementation Phases
1. **Phase 0**: Ray cluster setup (0.5 weeks)
2. **Phase 1**: Discrete transition matrices (1 week)
3. **Phase 2**: Score entropy loss (1 week)
4. **Phase 3**: Tweedie sampling (1 week)
5. **Phase 4**: Infilling & scaling (1 week)

## Available Documentation

### Core Libraries (in aidocs/)

#### Ray Documentation (Downloaded)
- `aidocs/ray_core_basics.md` - Tasks, actors, and parallel execution
- `aidocs/ray_train_overview.md` - Distributed training concepts
- `aidocs/ray_train_pytorch.md` - PyTorch integration guide
- `aidocs/ray_train_fashion_mnist_example.md` - Complete training example
- `aidocs/ray_train_checkpoints.md` - Checkpointing and fault tolerance
- `aidocs/ray_tune_overview.md` - Hyperparameter optimization
- `aidocs/ray_tune_pytorch_example.md` - CIFAR-10 tuning example
- `aidocs/ray_serve_overview.md` - Model deployment and serving

#### To Download
- **PyTorch**: Deep learning framework
- **Transformers**: Model architectures
- **NumPy/SciPy**: Numerical computing

### Project Documentation
- `docs/design_document.md` - Overall architecture and plan
- `docs/mercury_sedd_integration_plan.md` - Detailed integration roadmap
- `docs/mercury_sedd_technical_notes.md` - Implementation formulas and tips
- `docs/ray_distributed_setup.md` - Multi-node training setup
- `docs/DRY_IMPROVEMENTS.md` - Code quality guidelines

## Hardware Configuration

### Development (Mac M2)
- 8 CPU cores, 16GB RAM
- Head node for Ray cluster
- Light training and testing

### Training (Linux Workstation)
- 16 CPU cores, 2 GPUs, 64GB RAM
- Heavy distributed training
- Multi-GPU experiments

## Quick Commands

```bash
# Start Ray cluster
ray start --head  # On Mac
ray start --address='mac.local:6379' --num-gpus=2  # On Linux

# Train with score entropy
python train.py --loss=score_entropy --schedule=absorb

# Distributed training
ray submit ray_config/cluster.yaml train.py --num-gpus=2

# Generate with Tweedie sampling
python generate.py --sampling=tweedie --steps=100

# Infilling example
python generate.py --mode=infill --mask="The [MASK] of France is Paris"
```

## Performance Targets

- **Perplexity**: 25-75% reduction vs baseline
- **Speed**: 100+ tokens/sec (M2), 500+ tokens/sec (2xGPU)
- **MAUVE Score**: > 0.95 for conditional generation
- **Memory**: < 10% overhead vs standard diffusion
