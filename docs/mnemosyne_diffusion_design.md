# Titans-Augmented Diffusion Model: Comprehensive Design Document

## Executive Summary

This document describes how to build a language model that can remember what it reads and learn while generating text. Think of it like a student who gets better at understanding a textbook as they read through it.

## Table of Contents
1. [Core Concepts](#1-core-concepts-simple-explanations)
2. [Detailed Architecture](#2-detailed-architecture-with-hyperparameters)
3. [SoTA Testing Requirements](#3-state-of-the-art-testing-requirements)
4. [Memory Policy System](#4-memory-policy-system)
5. [Implementation Roadmap](#5-implementation-roadmap)
6. [Optimization Guide](#6-optimization-guide)
7. [Production Deployment](#7-production-deployment-guide)

## 1. Core Concepts (Simple Explanations)

### 1.1 What We're Building

```python
"""
Our model has three main parts:
1. Short-term memory: Like your working memory when reading a paragraph
2. Long-term memory: Like remembering important facts from earlier chapters
3. Learning system: Gets better at the specific document while reading it
"""

class SimplifiedModel:
    def __init__(self):
        # Part 1: Reads the current paragraph
        self.short_term_reader = AttentionModule()

        # Part 2: Remembers important things from before
        self.long_term_memory = MemoryBank()

        # Part 3: Learns patterns specific to this document
        self.learning_system = SurpriseDetector()
```

### 1.2 Key Ideas Explained Simply

1. **Surprise Score**: How unexpected something is
   - High surprise (0.8-1.0): "Wow, I've never seen this before!"
   - Medium surprise (0.4-0.8): "This is somewhat new"
   - Low surprise (0.0-0.4): "This follows the pattern I expected"

2. **Memory Update**: Like taking notes while reading
   - Important things (high surprise) → detailed notes
   - Expected things (low surprise) → brief notes or skip

3. **Test-Time Learning**: The model improves while being used
   - Like getting better at reading medical papers after reading several

## 2. Detailed Architecture with Hyperparameters

### 2.1 Complete Configuration System

```python
from dataclasses import dataclass
from typing import List, Dict

@dataclass
class MnemosyneConfig:
    """All hyperparameters for experimentation."""

    # Model Architecture
    model_dim: int = 4096
    num_attention_layers: int = 32
    num_attention_heads: int = 32
    attention_window_size: int = 4096
    vocab_size: int = 128256

    # Memory System
    memory_dim: int = 2048
    memory_num_layers: int = 8
    memory_capacity: int = 2_000_000  # Number of "slots" in memory
    memory_compression_ratio: int = 4

    # Surprise Detection
    surprise_threshold_high: float = 0.8    # "Very surprising"
    surprise_threshold_medium: float = 0.5  # "Somewhat surprising"
    surprise_threshold_low: float = 0.2     # "Not surprising"
    surprise_computation_method: str = "gradient_norm"  # or "reconstruction_error" or "both"
    surprise_window_size: int = 128  # Tokens to consider for surprise

    # Memory Update Policy
    memory_update_method: str = "adaptive"  # or "fixed" or "scheduled"
    memory_learning_rate: float = 0.01
    memory_decay_base: float = 0.99
    memory_decay_adaptive: bool = True
    memory_momentum: float = 0.9
    memory_update_frequency: int = 100  # Update every N tokens

    # Integration Strategy
    integration_method: str = "MAG"  # "MAC", "MAL", or "MAG"
    integration_gate_bias: float = 0.0
    integration_temperature: float = 1.0

    # Diffusion Process
    diffusion_timesteps: int = 1000
    noise_schedule: str = "cosine"  # or "linear" or "quadratic"
    sampling_method: str = "tweedie"  # or "ddpm" or "ddim"
    sampling_steps_min: int = 10
    sampling_steps_max: int = 1000

    # Training
    batch_size: int = 32
    learning_rate: float = 4e-4
    warmup_steps: int = 2000
    gradient_clip: float = 1.0
    mixed_precision: bool = True

    # Loss Weights
    score_entropy_weight: float = 0.7
    mask_prediction_weight: float = 0.3
    memory_reconstruction_weight: float = 0.1
    memory_coherence_weight: float = 0.05

    # Hierarchical Processing (Mercury-style)
    use_hierarchical: bool = True
    coarse_layers: int = 8
    fine_layers: int = 24
    coarse_to_fine_ratio: float = 0.25

    # Efficiency Settings
    use_flash_attention: bool = True
    use_gradient_checkpointing: bool = True
    memory_sharding_gpus: int = 1
    compile_model: bool = True  # PyTorch 2.0 compile

    # Evaluation
    eval_memory_retrieval: bool = True
    eval_long_range_coherence: bool = True
    eval_surprise_calibration: bool = True
    eval_generation_speed: bool = True
```

### 2.2 Building Blocks (Step by Step)

```python
class MemorySystemStepByStep:
    """Each method is one simple step."""

    def __init__(self, config: MnemosyneConfig):
        self.config = config

        # Step 1: Create memory storage (like a notebook)
        self.memory_storage = self._create_memory_storage()

        # Step 2: Create surprise detector (like a novelty sensor)
        self.surprise_detector = self._create_surprise_detector()

        # Step 3: Create memory updater (like a note-taker)
        self.memory_updater = self._create_memory_updater()

    def _create_memory_storage(self):
        """Step 1: Make a place to store memories."""
        return {
            'short_term': torch.zeros(1000, self.config.memory_dim),
            'long_term': torch.zeros(self.config.memory_capacity, self.config.memory_dim),
            'usage_counter': 0
        }

    def _create_surprise_detector(self):
        """Step 2: Make a system to detect new/surprising things."""
        return nn.Sequential(
            nn.Linear(self.config.model_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Output between 0 and 1
        )

    def _create_memory_updater(self):
        """Step 3: Make a system to update memories."""
        return nn.Sequential(
            nn.Linear(self.config.memory_dim + self.config.model_dim,
                     self.config.memory_dim),
            nn.ReLU(),
            nn.Linear(self.config.memory_dim, self.config.memory_dim)
        )

    def process_new_information_simple(self, new_text):
        """
        Simple step-by-step processing:
        1. Check how surprising the text is
        2. Decide if we should remember it
        3. Store it in memory if important
        """
        # Step 1: How surprising is this?
        surprise_score = self.surprise_detector(new_text)

        # Step 2: Should we remember it?
        should_remember = surprise_score > self.config.surprise_threshold_low

        # Step 3: Store if important
        if should_remember:
            self.store_in_memory(new_text, surprise_score)

        return surprise_score
```

### 2.3 Core Architecture Implementation

```python
class MnemosyneDiffusionLM:
    """
    Hybrid architecture combining:
    - Short-term memory: Bidirectional attention (LLaDA/SEDD style)
    - Long-term memory: Neural gradient-based memory (Titans)
    - Generation heads: Score entropy (SEDD) + Mask prediction (LLaDA)
    - Optimization: Hierarchical structure (Mercury)
    """

    def __init__(self, config: MnemosyneConfig):
        # Short-term memory system
        self.attention_blocks = BidirectionalTransformer(
            num_layers=config.num_attention_layers,
            dim=config.model_dim,
            window_size=config.attention_window_size
        )

        # Long-term memory system
        self.memory_module = NeuralMemoryModule(
            input_dim=config.model_dim,
            memory_dim=config.memory_dim,
            num_layers=config.memory_num_layers,
            capacity=config.memory_capacity
        )

        # Integration mechanism
        self.memory_integration = MemoryIntegrationStrategy(
            strategy=config.integration_method,
            dim=config.model_dim
        )

        # Generation heads
        self.score_head = ScoreEntropyHead(config)  # SEDD
        self.mask_head = MaskPredictionHead(config)  # LLaDA

        # Hierarchical optimization
        if config.use_hierarchical:
            self.coarse_processor = CoarseGenerator(config)  # Mercury
            self.fine_processor = FineGenerator(config)      # Mercury
```

## 3. State-of-the-Art Testing Requirements

### 3.1 Benchmark Suite Configuration

```python
@dataclass
class BenchmarkConfig:
    """Configuration for SoTA testing."""

    # Standard LLM Benchmarks
    run_mmlu: bool = True
    run_gsm8k: bool = True
    run_humaneval: bool = True
    run_hellaswag: bool = True

    # Long-Context Benchmarks
    run_scrolls: bool = True  # Long document tasks
    run_zeroscrolls: bool = True  # Zero-shot long context
    run_long_bench: bool = True  # Various long-context tasks
    max_context_test: int = 2_000_000  # Test up to 2M tokens

    # Memory-Specific Benchmarks
    run_needle_haystack: bool = True
    needle_positions: List[float] = [0.1, 0.3, 0.5, 0.7, 0.9]
    haystack_sizes: List[int] = [1000, 10000, 100000, 1000000]

    # Coherence Testing
    run_coherence_tests: bool = True
    coherence_distances: List[int] = [100, 1000, 10000, 100000]
    coherence_method: str = "semantic_similarity"  # or "perplexity_based"

    # Speed Benchmarks
    measure_throughput: bool = True
    throughput_context_sizes: List[int] = [1024, 4096, 16384, 65536]
    target_throughput: Dict[str, int] = {
        "short": 500,   # tokens/sec for < 4K context
        "medium": 200,  # tokens/sec for 4K-64K context
        "long": 100     # tokens/sec for > 64K context
    }

    # Ablation Studies
    ablation_components: List[str] = [
        "memory_only",
        "attention_only",
        "no_surprise_detection",
        "fixed_decay",
        "no_hierarchical"
    ]
```

### 3.2 Testing Pipeline

```python
class StateOfTheArtTesting:
    """Comprehensive testing for research validation."""

    def __init__(self, model, config: BenchmarkConfig):
        self.model = model
        self.config = config
        self.results = {}

    def run_all_benchmarks(self):
        """Run complete benchmark suite."""

        # 1. Standard LLM benchmarks
        if self.config.run_mmlu:
            self.results['mmlu'] = self.run_mmlu()

        # 2. Long-context specific
        if self.config.run_needle_haystack:
            self.results['needle_haystack'] = self.run_needle_in_haystack_grid()

        # 3. Memory system evaluation
        self.results['memory_metrics'] = self.evaluate_memory_system()

        # 4. Speed benchmarks
        if self.config.measure_throughput:
            self.results['throughput'] = self.measure_generation_speed()

        # 5. Ablation studies
        self.results['ablations'] = self.run_ablation_studies()

        return self.results

    def run_needle_in_haystack_grid(self):
        """Test retrieval at different positions and context sizes."""
        results = {}

        for haystack_size in self.config.haystack_sizes:
            for needle_position in self.config.needle_positions:
                # Create test case
                needle = "The secret code is ALPHA-7829."
                haystack = "Random text. " * (haystack_size // 10)

                # Insert needle at position
                position = int(len(haystack) * needle_position)
                test_text = haystack[:position] + needle + haystack[position:]

                # Test retrieval
                retrieval_accuracy = self.test_retrieval(
                    test_text,
                    "What is the secret code?",
                    expected="ALPHA-7829"
                )

                results[f"{haystack_size}_{needle_position}"] = retrieval_accuracy

        return results
```

## 4. Memory Policy System

### 4.1 Configurable Surprise Policies

```python
@dataclass
class SurprisePolicyConfig:
    """Fine-grained control over surprise detection and response."""

    # Surprise Computation
    surprise_methods: List[str] = ["gradient_norm", "reconstruction_error", "prediction_error"]
    surprise_combination: str = "weighted_average"  # or "max" or "learned"
    surprise_weights: List[float] = [0.5, 0.3, 0.2]

    # Adaptive Thresholds
    adaptive_thresholds: bool = True
    threshold_update_rate: float = 0.01
    threshold_momentum: float = 0.95

    # Per-Category Policies
    category_policies: Dict[str, Dict[str, float]] = {
        "factual": {
            "threshold_high": 0.7,
            "threshold_low": 0.3,
            "storage_priority": 0.9
        },
        "conversational": {
            "threshold_high": 0.8,
            "threshold_low": 0.4,
            "storage_priority": 0.5
        },
        "code": {
            "threshold_high": 0.6,
            "threshold_low": 0.2,
            "storage_priority": 1.0
        }
    }

    # Memory Allocation Policy
    allocation_strategy: str = "surprise_proportional"  # or "fixed" or "adaptive"
    high_surprise_allocation: float = 0.5  # 50% of memory for high surprise
    medium_surprise_allocation: float = 0.3  # 30% for medium
    low_surprise_allocation: float = 0.2  # 20% for low

    # Decay Policies
    decay_policy: str = "exponential"  # or "linear" or "step"
    decay_rates: Dict[str, float] = {
        "high_surprise": 0.99,   # Decay slowly
        "medium_surprise": 0.95,  # Decay moderately
        "low_surprise": 0.90     # Decay quickly
    }
```

### 4.2 Adaptive Surprise Policy Implementation

```python
class AdaptiveSurprisePolicy:
    """Implements configurable surprise policies."""

    def __init__(self, config: SurprisePolicyConfig):
        self.config = config
        self.running_stats = self._initialize_statistics()

    def compute_surprise(self, input_data, context, method=None):
        """Compute surprise using configured method."""

        if method is None:
            # Use all configured methods and combine
            surprises = []

            for i, method in enumerate(self.config.surprise_methods):
                score = self._compute_single_surprise(input_data, context, method)
                surprises.append(score * self.config.surprise_weights[i])

            if self.config.surprise_combination == "weighted_average":
                final_surprise = sum(surprises)
            elif self.config.surprise_combination == "max":
                final_surprise = max(surprises)
            else:  # learned
                final_surprise = self.surprise_combiner(torch.stack(surprises))
        else:
            final_surprise = self._compute_single_surprise(input_data, context, method)

        # Update running statistics if adaptive
        if self.config.adaptive_thresholds:
            self._update_statistics(final_surprise)

        return final_surprise

    def _compute_single_surprise(self, input_data, context, method):
        """Compute surprise using a specific method."""

        if method == "gradient_norm":
            # Compute gradient of loss w.r.t input
            loss = self.model.compute_loss(input_data, context)
            grad = torch.autograd.grad(loss, input_data, retain_graph=True)[0]
            surprise = torch.norm(grad, dim=-1).mean()

        elif method == "reconstruction_error":
            # Try to reconstruct input from memory
            reconstruction = self.model.reconstruct_from_memory(context)
            surprise = F.mse_loss(reconstruction, input_data)

        elif method == "prediction_error":
            # Predict next token and measure error
            prediction = self.model.predict_next(context)
            surprise = F.cross_entropy(prediction, input_data)

        return surprise

    def get_adaptive_threshold(self, category="general"):
        """Get current adaptive threshold for a category."""

        if not self.config.adaptive_thresholds:
            return self.config.category_policies[category]

        # Adapt based on recent surprise distribution
        stats = self.running_stats[category]

        # Set thresholds based on percentiles
        high_threshold = stats['percentile_90']
        low_threshold = stats['percentile_30']

        return {
            "threshold_high": high_threshold,
            "threshold_low": low_threshold
        }
```

## 5. Implementation Roadmap

### 5.1 Phase 1: Basic Components (Week 1)

```python
"""
Week 1: Build and test each component separately
Goal: Every component works in isolation
"""

class Week1Implementation:

    @staticmethod
    def day1_basic_attention():
        """Day 1: Implement basic bidirectional attention"""
        # Just the attention mechanism, no memory

    @staticmethod
    def day2_memory_storage():
        """Day 2: Implement memory storage system"""
        # Simple tensor storage with read/write

    @staticmethod
    def day3_surprise_detector():
        """Day 3: Build surprise detection network"""
        # Neural network that outputs 0-1 score

    @staticmethod
    def day4_memory_updater():
        """Day 4: Create memory update mechanism"""
        # System to modify memory based on input

    @staticmethod
    def day5_integration_test():
        """Day 5: Test components together"""
        # Make sure all pieces work together
```

### 5.2 Testing Each Component

```python
class ComponentTests:
    """Simple tests for each component."""

    def test_surprise_detector(self):
        """Test 1: Does surprise detector output reasonable scores?"""
        detector = SurpriseDetector(config)

        # Test case 1: Repeated pattern (low surprise)
        repeated = torch.tensor([1, 2, 3, 1, 2, 3, 1, 2, 3])
        score = detector(repeated)
        assert score < 0.3, "Repeated pattern should have low surprise"

        # Test case 2: Random pattern (high surprise)
        random = torch.randn(10)
        score = detector(random)
        assert score > 0.7, "Random pattern should have high surprise"

    def test_memory_storage(self):
        """Test 2: Can we store and retrieve from memory?"""
        memory = MemoryStorage(config)

        # Store something
        test_data = torch.randn(100, 512)
        memory.store(test_data, position=0)

        # Retrieve it
        retrieved = memory.retrieve(position=0)
        assert torch.allclose(test_data, retrieved), "Should retrieve what we stored"
```

### 5.3 Complete Implementation Schedule

#### Week 1: Foundation Components
- Day 1-2: Basic building blocks
- Day 3-4: Memory and surprise systems
- Day 5: Integration testing

#### Week 2: Memory Integration
- Day 1-2: Memory update algorithms
- Day 3-4: Surprise policy implementation
- Day 5: Memory-attention integration

#### Week 3: Diffusion Integration
- Day 1-2: Add SEDD score entropy
- Day 3-4: Add LLaDA masking
- Day 5: Combined loss functions

#### Week 4: Optimization
- Day 1-2: Hierarchical processing (Mercury)
- Day 3-4: Speed optimizations
- Day 5: Memory efficiency

#### Week 5: Testing & Tuning
- Day 1-2: Benchmark implementation
- Day 3-4: Hyperparameter optimization
- Day 5: Final evaluation

## 6. Optimization Guide

### 6.1 Hyperparameter Search Strategy

```python
@dataclass
class HyperparameterSearchConfig:
    """Configuration for finding optimal hyperparameters."""

    # Search space
    search_space = {
        # Memory dimensions
        "memory_dim": [512, 1024, 2048, 4096],
        "memory_layers": [4, 6, 8, 12],

        # Surprise thresholds
        "surprise_high": [0.6, 0.7, 0.8, 0.9],
        "surprise_low": [0.1, 0.2, 0.3, 0.4],

        # Learning rates
        "memory_lr": [0.001, 0.01, 0.1],
        "decay_rate": [0.9, 0.95, 0.99],

        # Integration strategies
        "integration": ["MAC", "MAL", "MAG"],
        "gate_temperature": [0.5, 1.0, 2.0],

        # Loss weights
        "score_weight": [0.5, 0.7, 0.9],
        "memory_weight": [0.05, 0.1, 0.2]
    }

    # Search method
    search_method: str = "bayesian"  # or "grid" or "random"
    num_trials: int = 100

    # Evaluation metric for optimization
    optimization_target: str = "combined_score"  # Weighted combination of metrics
    metric_weights: Dict[str, float] = {
        "perplexity": 0.3,
        "long_context_retrieval": 0.3,
        "generation_speed": 0.2,
        "memory_efficiency": 0.2
    }
```

### 6.2 Optimization Implementation

```python
class HyperparameterOptimizer:
    """Find best hyperparameters for your use case."""

    def __init__(self, config: HyperparameterSearchConfig):
        self.config = config
        self.study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler()
        )

    def objective(self, trial):
        """Single trial evaluation."""

        # Sample hyperparameters
        params = {
            "memory_dim": trial.suggest_categorical("memory_dim",
                self.config.search_space["memory_dim"]),
            "surprise_high": trial.suggest_float("surprise_high", 0.6, 0.9),
            "memory_lr": trial.suggest_loguniform("memory_lr", 1e-3, 1e-1),
            # ... more parameters
        }

        # Train small model with these parameters
        model = create_model(params)
        metrics = train_and_evaluate(model, small_dataset)

        # Compute combined score
        score = sum(
            metrics[key] * self.config.metric_weights[key]
            for key in self.config.metric_weights
        )

        return score

    def run_optimization(self):
        """Run full optimization."""
        self.study.optimize(self.objective, n_trials=self.config.num_trials)
        return self.study.best_params
```

## 7. Production Deployment Guide

### 7.1 Deployment Configuration

```python
@dataclass
class DeploymentConfig:
    """Settings for production deployment."""

    # Model serving
    serving_backend: str = "ray_serve"  # or "triton" or "torchserve"
    num_replicas: int = 4
    batch_timeout_ms: int = 50
    max_batch_size: int = 32

    # Memory management
    memory_persistence: bool = True
    memory_checkpoint_interval: int = 10000  # tokens
    memory_cache_size_gb: int = 32

    # Optimization
    use_int8_quantization: bool = True
    use_flash_attention: bool = True
    compile_model: bool = True

    # Monitoring
    log_surprise_scores: bool = True
    log_memory_usage: bool = True
    prometheus_port: int = 9090
```

### 7.2 Deployment Implementation

```python
class ProductionDeployment:
    """Deploy model for production use."""

    def __init__(self, config: DeploymentConfig):
        self.config = config

    def setup_serving(self):
        """Setup model serving infrastructure."""
        if self.config.serving_backend == "ray_serve":
            return self._setup_ray_serve()
        # ... other backends

    def _setup_ray_serve(self):
        """Ray Serve specific setup."""
        import ray
        from ray import serve

        ray.init()
        serve.start()

        @serve.deployment(
            num_replicas=self.config.num_replicas,
            ray_actor_options={"num_gpus": 1}
        )
        class MnemosyneModelServing:
            def __init__(self):
                self.model = load_model()
                self.memory_cache = {}

            async def __call__(self, request):
                # Handle inference request with memory
                return await self.generate_with_memory(request)
```

## Key Algorithms

### Memory Update Algorithm

```python
def update_memory(self, input_sequence, current_memory):
    """
    Update memory based on surprise and gradient information.
    """
    # Step 1: Compute surprise for input
    surprise = self.compute_surprise(input_sequence, current_memory)

    # Step 2: Compute memory loss (associative)
    memory_output = self.memory_net(current_memory)
    reconstruction = self.reconstruct_from_memory(memory_output)
    memory_loss = F.mse_loss(reconstruction, input_sequence)

    # Step 3: Compute gradients w.r.t memory parameters
    memory_grad = torch.autograd.grad(
        memory_loss,
        self.memory_net.parameters(),
        create_graph=True  # Allow higher-order gradients
    )

    # Step 4: Adaptive decay based on surprise and capacity
    decay_rate = self.compute_adaptive_decay(
        surprise,
        self.memory_usage,
        self.capacity
    )

    # Step 5: Update memory with momentum
    updated_memory = (
        decay_rate * current_memory +
        self.base_lr * surprise * memory_grad
    )

    return updated_memory, surprise
```

### Memory-Augmented Diffusion Process

```python
def diffusion_forward_with_memory(self, x_t, timestep, memory_state):
    """
    Forward pass combining short-term attention and long-term memory.
    """
    # Segment input if longer than attention window
    segments = self.segment_input(x_t, self.attention_window)
    outputs = []

    for segment in segments:
        # Short-term processing
        attn_output = self.attention_blocks(segment, timestep)

        # Long-term memory query
        memory_output = self.query_memory(memory_state, segment)

        # Integration based on strategy
        if self.integration_strategy == "MAG":  # Memory as Gate
            gate = torch.sigmoid(self.memory_gate(
                torch.cat([attn_output, memory_output], dim=-1)
            ))
            combined = gate * attn_output + (1 - gate) * memory_output

        elif self.integration_strategy == "MAC":  # Memory as Context
            combined = self.attention_blocks(
                torch.cat([memory_output, segment], dim=1),
                timestep
            )

        elif self.integration_strategy == "MAL":  # Memory as Layer
            combined = self.memory_layer(attn_output, memory_output)

        outputs.append(combined)

        # Update memory with segment information
        memory_state, surprise = self.update_memory(segment, memory_state)

    return torch.cat(outputs, dim=1), memory_state
```

### Long-Context Generation

```python
def generate_long_context(self, prompt, max_length=1_000_000):
    """
    Generate very long sequences with dynamic memory.
    """
    # Initialize memory state
    memory_state = self.initialize_memory()

    # Encode prompt into memory
    memory_state = self.encode_prompt_to_memory(prompt, memory_state)

    # Generation loop
    generated = prompt
    position = len(prompt)

    while position < max_length:
        # Get current context window
        if position < self.attention_window:
            context = generated
        else:
            # Use sliding window + memory
            context = generated[-self.attention_window:]

        # Generate next segment with memory
        next_segment, memory_state = self.generate_segment(
            context,
            memory_state,
            position
        )

        generated = torch.cat([generated, next_segment])
        position += len(next_segment)

        # Periodic memory optimization
        if position % 10000 == 0:
            memory_state = self.optimize_memory(memory_state)

    return generated
```

## Summary

This design enables:
1. **Ultra-long context**: Handle 2M+ tokens efficiently
2. **Test-time adaptation**: Model improves while being used
3. **Configurable policies**: Every aspect can be tuned
4. **Production ready**: Includes deployment and monitoring
5. **Research friendly**: Comprehensive benchmarking and ablations

The modular design allows testing different hypotheses and finding optimal configurations for specific use cases.
