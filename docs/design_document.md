# Mercury Diffusion Language Model - Design Document

## Overview
Based on the paper "Mercury: Ultra-Fast Language Models Based on Diffusion" by Inception Labs, we'll implement a simplified version of their diffusion-based language model architecture.

## Key Concepts from the Paper

### 1. Diffusion Process
- **Forward Process**: Starts with clean text data and progressively adds noise over T timesteps
- **Reverse Process**: Starts with noise and iteratively denoises to generate clean text
- **Parallel Generation**: Unlike autoregressive models, generates multiple tokens simultaneously

### 2. Architecture
- **Base**: Transformer architecture (ensures compatibility with existing optimizations)
- **Training**: Denoising diffusion objective instead of autoregressive loss
- **Context Length**: Support for up to 32k tokens (we'll start smaller)

### 3. Training Objective
The model minimizes a denoising loss:
```
L(x) = -E_t[γ(t) · E_z_t~q log p_θ(x|z_t)]
```

## Simplified Implementation Plan

### Phase 1: Core Components
1. **Diffusion Schedule**: Implement noise scheduling (linear/cosine)
2. **Transformer Backbone**: Use a small transformer for proof-of-concept
3. **Denoising Network**: Transformer that predicts clean text from noisy input

### Phase 2: Training Infrastructure
1. **Data Preprocessing**: Tokenization and noise injection
2. **Training Loop**: Implement diffusion training objective
3. **Sampling**: Multi-step denoising for generation

### Phase 3: Generation
1. **Parallel Sampling**: Generate multiple tokens per step
2. **Coarse-to-Fine**: Iterative refinement process

## Technical Specifications

### Model Architecture
- **Model Size**: ~50M parameters (suitable for M2 hardware)
- **Layers**: 6-8 transformer layers
- **Hidden Size**: 512
- **Attention Heads**: 8
- **Vocab Size**: 32k (using pre-trained tokenizer)

### Diffusion Parameters
- **Timesteps**: 1000 (can be reduced for faster training)
- **Noise Schedule**: Cosine schedule (better than linear)
- **Sampling Steps**: 50-100 (fewer steps for faster inference)

### Training Setup
- **Dataset**: Small coding dataset (The Stack, filtered for Python)
- **Batch Size**: 8-16 (memory constraints on M2)
- **Sequence Length**: 512 tokens
- **Learning Rate**: 1e-4 with warmup
- **Optimizer**: AdamW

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
- **Speed**: Tokens per second during generation (performance test validation)
- **Convergence**: Training loss and validation perplexity (property-based tests)
- **Correctness**: All mathematical properties verified through property tests

## File Structure
```
src/
├── models/
│   ├── transformer.py       # Base transformer
│   ├── diffusion.py         # Diffusion components
│   └── mercury.py           # Main model class
├── training/
│   ├── dataset.py           # Data loading
│   ├── train.py             # Training loop
│   └── utils.py             # Training utilities
├── inference/
│   ├── sampler.py           # Diffusion sampling
│   └── generate.py          # Generation interface
└── experiments/
    └── simple_test.py       # Basic functionality test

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

## Next Steps (TDD Implementation)
1. Set up the basic project structure with test framework
2. **Red Phase**: Write failing tests for diffusion schedule
3. **Green Phase**: Implement minimal diffusion schedule to pass tests
4. **Refactor Phase**: Improve diffusion schedule implementation
5. Repeat TDD cycle for each component:
   - Transformer layers
   - Mercury model
   - Training pipeline
   - Sampling/generation
6. Integration testing with synthetic data

## Simplifications from Original Paper
- Much smaller model size (50M vs billions)
- Simplified noise schedule
- Basic transformer instead of optimized architecture
- Single GPU training instead of distributed
- Limited context length (512 vs 32k)
- No advanced inference optimizations

This design provides a foundation for understanding diffusion-based language models while remaining feasible for M2 hardware constraints.
