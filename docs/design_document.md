# Mercury Diffusion Language Model - Design Document

## Overview
Based on the paper "Mercury: Ultra-Fast Language Models Based on Diffusion" by Inception Labs, we'll implement a simplified version of their diffusion-based language model architecture. Additionally, we'll integrate state-of-the-art techniques from the SEDD (Score Entropy Discrete Diffusion) paper to achieve GPT-2 level quality while maintaining Mercury's speed advantages.

## Key Concepts from the Papers

### 1. Mercury - Ultra-Fast Generation
- **Parallel Generation**: Unlike autoregressive models, generates multiple tokens simultaneously
- **Coarse-to-Fine**: Iterative refinement process for quality generation
- **Speed Focus**: 1000+ tokens/sec on modern hardware

### 2. SEDD - State-of-the-Art Quality
- **Score Entropy Loss**: Novel training objective specifically designed for discrete diffusion
- **Concrete Scores**: Models probability ratios p_t(y)/p_t(x) instead of clean data
- **Discrete Tweedie**: Optimal denoising strategy using learned ratios
- **Arbitrary Infilling**: Generate from any position without special training

### 3. Unified Architecture
- **Base**: Transformer architecture (ensures compatibility with existing optimizations)
- **Training**: Score entropy loss instead of cross-entropy
- **Diffusion**: Discrete transition matrices (Q_uniform, Q_absorb) instead of continuous schedules
- **Context Length**: Support for up to 32k tokens (we'll start smaller)

### 4. Training Objectives
**Mercury's Denoising Loss**:
```
L(x) = -E_t[γ(t) · E_z_t~q log p_θ(x|z_t)]
```

**SEDD's Score Entropy Loss** (we'll use this):
```
L_DSE = E[∑_y w_xy * (s_θ(x)_y - p(y|x_0)/p(x|x_0) * log(s_θ(x)_y))]
```

## Enhanced Implementation Plan (Mercury + SEDD + Ray)

### Phase 0: Ray Infrastructure Setup (Week 0.5)
1. **Ray Cluster**: Configure Mac as head node, Linux workstation as worker
2. **Environment Sync**: Ensure consistent Python environments across nodes
3. **Network Setup**: Configure SSH keys and Ray cluster YAML
4. **Testing**: Verify Ray can see all GPUs and distribute work

### Phase 1: Foundation - Discrete Transition Matrices (Week 1)
1. **Transition Matrices**: Implement Q_uniform and Q_absorb for discrete diffusion
2. **Efficient Computation**: Closed-form solutions for exp(σ(t)Q)
3. **Forward Process**: Replace continuous schedules with discrete transitions
4. **Testing**: Verify matrix properties and transition probabilities
5. **Ray Integration**: Wrap components in Ray actors for distributed compute

### Phase 2: Core Innovation - Score Entropy Loss (Week 2)
1. **Model Architecture**: Modify transformer to output log probability ratios
2. **Score Entropy Loss**: Implement denoising score entropy (Eq. 10 from SEDD)
3. **Training Loop**: Update training with new loss function
4. **Stability**: Add gradient clipping and warmup strategies
5. **Ray Train**: Integrate with Ray Train for distributed training

### Phase 3: Optimal Sampling - Tweedie Methods (Week 3)
1. **Discrete Tweedie**: Implement optimal denoising formula
2. **τ-Leaping**: Parallel token updates using learned ratios
3. **Sampling Comparison**: Benchmark vs standard methods
4. **Quality Metrics**: MAUVE scores for generation evaluation
5. **Ray Tune**: Hyperparameter search for sampling parameters

### Phase 4: Advanced Features & Scaling (Week 4)
1. **Arbitrary Infilling**: Conditional generation via Bayes rule
2. **Flexible Masking**: Support for any position prompting
3. **Multi-GPU Inference**: Distribute generation across available GPUs
4. **Production Pipeline**: Ray Serve for model deployment

## Technical Specifications

### Model Architecture
- **Model Size**: ~50M parameters (suitable for M2 hardware)
- **Layers**: 6-8 transformer layers
- **Hidden Size**: 512
- **Attention Heads**: 8
- **Vocab Size**: 32k (using pre-trained tokenizer)
- **Output**: Log probability ratios (not raw logits)

### Diffusion Parameters
- **Timesteps**: 1000 (can be reduced for faster training)
- **Transition Matrices**: Q_uniform (fully connected) or Q_absorb (MASK state)
- **Sampling Steps**: 50-100 with Tweedie (10x fewer than standard)
- **Score Network**: Outputs ratios p_t(y)/p_t(x) for all token pairs

### Training Setup
- **Dataset**: Small coding dataset (The Stack, filtered for Python)
- **Batch Size**: 8-16 (M2) or 32-64 (2x GPU workstation)
- **Sequence Length**: 512 tokens
- **Learning Rate**: 1e-4 with warmup
- **Optimizer**: AdamW with gradient clipping
- **Loss Function**: Score Entropy (not cross-entropy)
- **Loss Warmup**: Start with weight 0.1, increase to 1.0

### Distributed Training with Ray
- **Framework**: Ray for distributed training and hyperparameter tuning
- **Cluster Setup**: 
  - Head node: Mac M2 (development & coordination)
  - Worker nodes: Linux workstation with 2 GPUs (heavy training)
- **Data Parallel**: Automatic sharding across GPUs
- **Fault Tolerance**: Automatic checkpointing and recovery
- **Ray Tune**: Hyperparameter optimization across the cluster
- **Ray Train**: Distributed training with PyTorch backend

## Dataset Selection for M2 Hardware
Given M2 memory constraints, we'll use:
1. **The Stack** (Python subset) - ~2GB of clean Python code
2. **CodeSearchNet** - Python portion only
3. **Synthetic Data** - Simple coding patterns for initial testing

## Implementation Strategy - Test Driven Development (TDD)

### 1. TDD Approach
- **Red-Green-Refactor**: Write failing tests first, implement minimal code to pass, then refactor
- **Test-First Design**: Define expected behavior through tests before implementation
- **Continuous Integration**: Run tests frequently to catch regressions early

### 2. Testing Strategy
- **Unit Tests**: Test individual components (diffusion schedule, transformer layers, etc.)
- **Integration Tests**: Test component interactions (model + sampler, training pipeline)
- **Property Tests**: Test mathematical properties (noise schedule properties, loss convergence)
- **Performance Tests**: Validate memory usage and speed constraints for M2

### 3. Test Structure
```
tests/
├── unit/
│   ├── test_diffusion_schedule.py    # Noise schedule tests
│   ├── test_transformer.py           # Transformer component tests
│   ├── test_mercury_model.py         # Main model tests
│   └── test_sampling.py              # Sampling algorithm tests
├── integration/
│   ├── test_training_pipeline.py     # End-to-end training
│   ├── test_inference_pipeline.py    # End-to-end generation
│   └── test_data_loading.py          # Dataset integration
├── property/
│   ├── test_diffusion_properties.py  # Mathematical properties
│   └── test_convergence.py           # Training convergence
└── performance/
    ├── test_memory_usage.py          # M2 memory constraints
    └── test_speed_benchmarks.py      # Generation speed tests
```

### 4. Development Phases with TDD

#### Phase 1: Core Components (TDD)
1. **Test Noise Schedule**: Write tests for linear/cosine schedules
2. **Test Transformer**: Write tests for attention, feedforward, embedding layers
3. **Test Diffusion Process**: Write tests for forward/reverse processes
4. **Implement Components**: Write minimal code to pass tests

#### Phase 2: Training Infrastructure (TDD)
1. **Test Data Pipeline**: Write tests for tokenization, batching, noise injection
2. **Test Loss Function**: Write tests for denoising loss computation
3. **Test Training Loop**: Write tests for gradient updates, learning rate scheduling
4. **Implement Training**: Write code to pass all training tests

#### Phase 3: Generation (TDD)
1. **Test Sampling**: Write tests for multi-step denoising
2. **Test Parallel Generation**: Write tests for simultaneous token generation
3. **Test Quality Metrics**: Write tests for BLEU score computation
4. **Implement Generation**: Write code to pass generation tests

### 5. Test-Driven Evaluation Metrics
- **Quality**: BLEU score on code generation (with comprehensive test suite)
- **Perplexity**: Target 25-75% reduction vs baseline (SEDD benchmark)
- **Speed**: Maintain 1000+ tokens/sec (Mercury benchmark)
- **MAUVE Score**: > 0.95 for conditional generation
- **Convergence**: Score entropy loss and validation perplexity
- **Correctness**: All mathematical properties verified through property tests

## File Structure
```
src/
├── models/
│   ├── transformer.py       # Base transformer with ratio outputs
│   ├── diffusion.py         # Transition matrices (Q_uniform, Q_absorb)
│   ├── mercury.py           # Main model class
│   └── losses.py            # Score entropy loss implementation
├── training/
│   ├── dataset.py           # Ray-compatible distributed data loading
│   ├── train.py             # Training loop with score entropy
│   ├── distributed.py       # Ray Train integration
│   └── utils.py             # Training utilities
├── inference/
│   ├── sampler.py           # Tweedie sampling methods
│   ├── generate.py          # Generation interface
│   ├── infilling.py         # Arbitrary position generation
│   └── serve.py             # Ray Serve deployment
├── ray_config/
│   ├── cluster.yaml         # Ray cluster configuration
│   ├── tune_config.py       # Hyperparameter search spaces
│   └── train_config.py      # Distributed training settings
└── experiments/
    ├── simple_test.py       # Basic functionality test
    └── distributed_test.py  # Multi-node training test

tests/
├── unit/
│   ├── test_diffusion_schedule.py    # Noise schedule tests
│   ├── test_transformer.py           # Transformer component tests
│   ├── test_mercury_model.py         # Main model tests
│   └── test_sampling.py              # Sampling algorithm tests
├── integration/
│   ├── test_training_pipeline.py     # End-to-end training
│   ├── test_inference_pipeline.py    # End-to-end generation
│   └── test_data_loading.py          # Dataset integration
├── property/
│   ├── test_diffusion_properties.py  # Mathematical properties
│   └── test_convergence.py           # Training convergence
└── performance/
    ├── test_memory_usage.py          # M2 memory constraints
    └── test_speed_benchmarks.py      # Generation speed tests

conftest.py                           # Pytest configuration
requirements.txt                      # Dependencies
pytest.ini                          # Test configuration
```

## Next Steps (Enhanced TDD Implementation)
1. **Phase 1 - Transition Matrices** (Red-Green-Refactor):
   - Write tests for Q_uniform and Q_absorb properties
   - Implement matrices with efficient exp(σQ) computation
   - Refactor for memory efficiency
   
2. **Phase 2 - Score Entropy Loss** (Red-Green-Refactor):
   - Write tests for loss positivity and gradients
   - Implement denoising score entropy
   - Refactor for numerical stability
   
3. **Phase 3 - Tweedie Sampling** (Red-Green-Refactor):
   - Write tests for sampling distribution
   - Implement discrete Tweedie formula
   - Refactor for speed optimization
   
4. **Phase 4 - Infilling** (Red-Green-Refactor):
   - Write tests for arbitrary masking
   - Implement Bayes rule conditioning
   - Refactor for clean API
   
5. **Integration Testing**:
   - End-to-end training with score entropy
   - Generation quality benchmarks
   - Speed vs quality trade-offs

## Key Innovations from Paper Integration
- **From Mercury**: Parallel token generation architecture for speed
- **From SEDD**: Score entropy loss for superior quality
- **Combined**: State-of-the-art quality at unprecedented speed

## Simplifications from Original Papers
- Much smaller model size (50M vs billions)
- Single GPU training instead of distributed
- Limited context length (512 vs 32k)
- Simplified inference engine (no custom kernels yet)
- Basic transformer instead of heavily optimized architecture

## Expected Performance
- **Quality**: 25-75% perplexity reduction vs standard diffusion
- **Speed**: 
  - 100+ tokens/sec on M2 (single device)
  - 500+ tokens/sec on 2x GPU workstation
- **Scaling**: Near-linear with Ray distributed training
- **Flexibility**: Arbitrary position infilling without special training
- **Efficiency**: 10x fewer sampling steps with Tweedie

## Ray Configuration Examples

### Cluster Setup (ray_config/cluster.yaml)
```yaml
cluster_name: mercury-sedd
head_node:
  node_ip: mac.local  # M2 Mac
  resources: {"CPU": 8, "memory": 16e9}
worker_nodes:
  - node_ip: workstation.local
    resources: {"CPU": 16, "GPU": 2, "memory": 64e9}
```

### Training Command
```bash
# Start Ray cluster
ray start --head --node-ip-address=mac.local

# Submit distributed training job
ray submit ray_config/cluster.yaml train.py \
  --num-gpus=2 \
  --batch-size=64 \
  --loss=score_entropy
```

This enhanced design combines Mercury's speed, SEDD's quality, and Ray's distributed capabilities - enabling efficient training across heterogeneous hardware while maintaining the simplicity needed for research and development.
