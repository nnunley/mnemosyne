# Mercury Diffusion Language Model - Design Document

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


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

### Phase 5+: Test-Time Learning Integration (Future Enhancement)
**TTRL Integration**: Comprehensive test-time reinforcement learning system that unifies all test-time behaviors under a single learning framework. See `docs/implementation/TTRL_Integration_Strategy.md` for detailed implementation strategy.

**Key Components**:
- **Mercury Enhancement**: Multi-candidate parallel generation with consensus-based learning
- **SEDD Optimization**: Adaptive Tweedie parameter tuning based on generation quality
- **Unified Learning**: Cross-component RL updates using majority voting rewards
- **Expected Benefits**: 30-50% quality improvement, 50-100% reasoning gains, continuous self-improvement

**Implementation Timeline**: 13-18 weeks across 3 phases (Mercury-TTRL → SEDD Integration → Full Multi-Component)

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

## Memory Optimization Strategy

### M2 Hardware Constraints
- **Available Memory**: 16GB unified memory (shared between CPU/GPU)
- **Model Size Target**: 50M parameters (~200MB in fp32, ~100MB in fp16)
- **Batch Processing**: Dynamic batching based on sequence length
- **Memory Monitoring**: Real-time tracking during training

### Optimization Techniques
1. **Gradient Accumulation**:
   ```python
   # Effective batch size = micro_batch_size * accumulation_steps
   accumulation_steps = 4  # For M2
   micro_batch_size = 2    # Fits in memory
   ```

2. **Activation Checkpointing**:
   ```python
   # Trade compute for memory in transformer layers
   from torch.utils.checkpoint import checkpoint

   def forward(self, x):
       for layer in self.layers:
           x = checkpoint(layer, x)  # Recompute on backward
       return x
   ```

3. **Mixed Precision Training**:
   ```python
   # Use fp16 for reduced memory usage
   scaler = torch.cuda.amp.GradScaler()
   with torch.cuda.amp.autocast():
       loss = model(batch)
   ```

4. **Memory Profiling**:
   ```python
   # Profile memory usage
   import torch.profiler
   with torch.profiler.profile(
       activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
       profile_memory=True
   ) as prof:
       model.train_step(batch)
   ```

## Performance Benchmarking Framework

### Baseline Metrics
- **Current Implementation**: Establish baseline before optimization
- **Target Metrics**:
  - Perplexity: 25-75% reduction
  - Speed: 100+ tokens/sec (M2), 500+ (GPU workstation)
  - Memory: <8GB peak usage on M2
  - Latency: <100ms for single token generation

### Benchmarking Methodology
1. **Per-Phase Metrics**:
   ```python
   metrics = {
       'phase': 'score_entropy',
       'perplexity': 45.2,
       'tokens_per_sec': 125,
       'memory_gb': 6.5,
       'loss': 2.34
   }
   ```

2. **A/B Testing Framework**:
   ```python
   # Compare implementations
   results_a = benchmark(model_a, test_data)
   results_b = benchmark(model_b, test_data)
   compare_results(results_a, results_b)
   ```

3. **Automated Regression Detection**:
   ```python
   # CI/CD integration
   if new_metrics['perplexity'] > baseline['perplexity'] * 1.05:
       raise RegressionError("Performance regression detected")
   ```

4. **Profiling Tools**:
   - PyTorch Profiler for GPU/CPU analysis
   - Memory profiler for allocation tracking
   - Ray Dashboard for distributed metrics
   - Custom metrics collection with wandb/tensorboard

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
- **Memory Leak Tests**: Detect memory leaks with tracemalloc
- **Distributed System Tests**: Failure scenarios for Ray cluster
- **Regression Tests**: Automated performance regression detection

### 3. Extended Testing Patterns
```python
# Property-based testing with Hypothesis
from hypothesis import given, strategies as st

@given(st.integers(min_value=1, max_value=1000))
def test_noise_schedule_properties(timesteps):
    schedule = NoiseSchedule(timesteps)
    assert schedule.betas.min() >= 0
    assert schedule.betas.max() <= 1
    assert torch.allclose(schedule.alphas + schedule.betas, 1.0)

# Memory leak detection
import tracemalloc
tracemalloc.start()
# ... run training loop ...
current, peak = tracemalloc.get_traced_memory()
assert peak < 8 * 1024 * 1024 * 1024  # 8GB limit

# Distributed failure testing
@pytest.mark.distributed
def test_worker_failure_recovery():
    with simulate_worker_failure(worker_id=1):
        result = distributed_train()
        assert result.completed_successfully
```

### 4. Test Structure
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

## Documentation Standards

### Code Documentation
1. **Module Docstrings**:
   ```python
   """
   Module: diffusion.py

   Implements discrete diffusion schedules using transition matrices.
   Based on SEDD paper (Lou et al., 2023).

   Key Classes:
       - NoiseSchedule: Base class for diffusion schedules
       - UniformSchedule: Q_uniform transition matrix
       - AbsorbSchedule: Q_absorb with MASK state

   Example:
       schedule = UniformSchedule(timesteps=1000, vocab_size=32000)
       noisy = schedule.forward_process(tokens, t=500)
   """
   ```

2. **Function Documentation**:
   ```python
   def compute_transition_matrix(
       self,
       t: float,
       x: torch.Tensor
   ) -> torch.Tensor:
       """
       Compute transition probabilities exp(σ(t)Q).

       Args:
           t: Timestep in [0, 1]
           x: Current token indices [batch_size, seq_len]

       Returns:
           Transition probabilities [batch_size, seq_len, vocab_size]

       Raises:
           ValueError: If t outside [0, 1]

       Note:
           Uses closed-form solution for efficiency.
           Memory complexity: O(batch_size * seq_len * vocab_size)
       """
   ```

3. **API Reference Format**:
   - Clear type hints for all parameters
   - Examples for complex functions
   - Performance characteristics documented
   - Mathematical formulas in docstrings

### Code Style Guide
- Follow PEP 8 with 88-character line limit (Black formatter)
- Use type hints for all public APIs
- Prefer descriptive names over comments
- Group imports: stdlib, third-party, local
- Use dataclasses for configuration objects

## Error Handling and Resilience

### Exception Hierarchy
```python
class DiffusionError(Exception):
    """Base exception for diffusion model errors."""

class TrainingError(DiffusionError):
    """Errors during training process."""

class SamplingError(DiffusionError):
    """Errors during generation/sampling."""

class DistributedError(DiffusionError):
    """Errors in distributed training."""
```

### Error Handling Patterns
1. **Graceful Degradation**:
   ```python
   try:
       # Try distributed training
       result = ray_train(model, data)
   except DistributedError:
       logger.warning("Distributed training failed, falling back to single GPU")
       result = local_train(model, data)
   ```

2. **Exponential Backoff with Jitter**:
   ```python
   @retry(
       stop=stop_after_attempt(3),
       wait=wait_exponential(multiplier=1, min=4, max=10),
       retry=retry_if_exception_type(TransientError)
   )
   def fetch_batch(self):
       return self.data_loader.next()
   ```

3. **Circuit Breaker Pattern**:
   ```python
   class WorkerCircuitBreaker:
       def __init__(self, failure_threshold=3, timeout=60):
           self.failures = 0
           self.threshold = failure_threshold
           self.timeout = timeout
           self.last_failure = None

       def call(self, func, *args, **kwargs):
           if self.is_open():
               raise CircuitOpenError("Worker circuit breaker is open")
           try:
               result = func(*args, **kwargs)
               self.reset()
               return result
           except Exception as e:
               self.record_failure()
               raise
   ```

4. **Health Checks**:
   ```python
   @ray.remote
   class WorkerHealthCheck:
       async def check_health(self):
           checks = {
               'gpu_available': torch.cuda.is_available(),
               'memory_available': psutil.virtual_memory().percent < 90,
               'model_loaded': self.model is not None,
               'last_heartbeat': time.time()
           }
           return all(checks.values()), checks
   ```

## Next Steps (Enhanced TDD Implementation)
1. **Phase 1 - Transition Matrices** (Red-Green-Refactor):
   - Write tests for Q_uniform and Q_absorb properties
   - Implement matrices with efficient exp(σQ) computation
   - Refactor for memory efficiency
   - Add memory profiling tests

2. **Phase 2 - Score Entropy Loss** (Red-Green-Refactor):
   - Write tests for loss positivity and gradients
   - Implement denoising score entropy
   - Refactor for numerical stability
   - Add gradient clipping and monitoring

3. **Phase 3 - Tweedie Sampling** (Red-Green-Refactor):
   - Write tests for sampling distribution
   - Implement discrete Tweedie formula
   - Refactor for speed optimization
   - Benchmark against baseline sampling

4. **Phase 4 - Infilling** (Red-Green-Refactor):
   - Write tests for arbitrary masking
   - Implement Bayes rule conditioning
   - Refactor for clean API
   - Add integration tests for various mask patterns

5. **Integration Testing**:
   - End-to-end training with score entropy
   - Generation quality benchmarks
   - Speed vs quality trade-offs
   - Distributed system failure scenarios
   - Memory leak detection across all components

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