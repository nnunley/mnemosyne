# Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach

**Paper**: arXiv:2502.05171
**Authors**: Jonas Geiping, Sean McLeish, Neel Jain, John Kirchenbauer, and 5 others
**URL**: https://arxiv.org/abs/2502.05171
**Date**: February 2025

## Abstract

This paper introduces a novel language model architecture that scales test-time computation by implicitly reasoning in latent space. Unlike mainstream reasoning approaches that generate more tokens, this method uses a recurrent block that can unroll to arbitrary depth at test-time, enabling iterative improvement of reasoning without expanding token generation.

## Key Technical Contributions

### 1. Recurrent Depth Architecture
- **Arbitrary Depth Unrolling**: Recurrent blocks can iterate multiple times at test-time
- **Latent Space Reasoning**: Performs computation in hidden representations
- **No Token Expansion**: Improves reasoning without generating additional tokens
- **Flexible Computation**: Dynamically adjust computational depth based on task complexity

### 2. Training Without Specialized Data
- **Standard Training**: No need for chain-of-thought or reasoning-specific datasets
- **Implicit Learning**: Model learns to use recurrent depth naturally
- **Small Context Windows**: Works effectively even with limited context
- **General Purpose**: Applicable to various reasoning tasks

### 3. Latent Reasoning Capabilities
- **Non-Verbal Reasoning**: Captures reasoning types not easily expressed in words
- **Iterative Refinement**: Each recurrence refines the internal representation
- **Computational Scaling**: 3.5B model can match 50B model performance
- **Efficiency**: More compute-efficient than token-based reasoning

## Performance Results

### Model Scale and Training
- **3.5B Parameter Model**: Proof-of-concept implementation
- **800B Tokens**: Comprehensive pretraining corpus
- **50B Equivalent Performance**: Through test-time depth scaling
- **Reasoning Benchmarks**: Significant improvements across multiple tasks

### Efficiency Gains
- **No Token Overhead**: Avoids verbose chain-of-thought generation
- **Flexible Depth**: Adjust computation based on problem difficulty
- **Memory Efficient**: Operates within standard context windows
- **Inference Scaling**: Better performance without model size increase

## Technical Architecture

### Recurrent Latent Reasoning Block
```python
class RecurrentLatentReasoning(nn.Module):
    def __init__(self, d_model, max_depth=10):
        super().__init__()
        self.d_model = d_model
        self.max_depth = max_depth

        # Recurrent reasoning cell
        self.reasoning_cell = nn.GRUCell(d_model, d_model)

        # Depth controller (learned or heuristic)
        self.depth_controller = DepthController(d_model)

        # Layer norm for stability
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x, adaptive_depth=True):
        # Initial hidden state
        h = x

        # Determine computation depth
        if adaptive_depth:
            depth = self.depth_controller(x)  # Dynamic depth
        else:
            depth = self.max_depth  # Fixed depth

        # Iterative latent reasoning
        for i in range(depth):
            h_prev = h
            h = self.reasoning_cell(x, h)
            h = self.layer_norm(h)

            # Optional: early stopping based on convergence
            if self.has_converged(h, h_prev):
                break

        return h
```

### Adaptive Depth Control
```python
class DepthController(nn.Module):
    def __init__(self, d_model, max_depth=10):
        super().__init__()
        self.complexity_estimator = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
        self.max_depth = max_depth

    def forward(self, x):
        # Estimate problem complexity
        complexity = self.complexity_estimator(x.mean(dim=1))

        # Convert to depth (1 to max_depth)
        depth = 1 + (complexity * (self.max_depth - 1)).round().int()

        return depth
```

## Relevance to Titans Implementation

### 1. Test-Time Compute Synergy
```python
class MnemosyneWithLatentReasoning:
    def __init__(self, mnemosyne_config, reasoning_config):
        self.mnemosyne_memory = MnemosyneMemory(mnemosyne_config)
        self.latent_reasoner = RecurrentLatentReasoning(**reasoning_config)

    def process_with_reasoning(self, input_sequence):
        # Step 1: Initial encoding
        hidden_states = self.encode(input_sequence)

        # Step 2: Latent reasoning with adaptive depth
        reasoned_states = self.latent_reasoner(hidden_states)

        # Step 3: Compute surprise with reasoning-enhanced states
        surprise = self.compute_surprise(reasoned_states)

        # Step 4: Store high-quality reasoned representations
        if surprise > self.threshold:
            self.mnemosyne_memory.store(reasoned_states, surprise)

        # Step 5: Retrieve and reason over memories
        memories = self.mnemosyne_memory.recall(reasoned_states)
        enhanced_memories = self.latent_reasoner(memories)

        return self.decode(enhanced_memories)
```

### 2. Memory-Guided Depth Control
```python
class MemoryAdaptiveDepth:
    def __init__(self):
        self.depth_predictor = nn.Linear(d_model * 2, 1)

    def compute_reasoning_depth(self, current_input, memory_context):
        # Use memory to determine how much reasoning is needed
        memory_complexity = self.estimate_memory_complexity(memory_context)
        input_complexity = self.estimate_input_complexity(current_input)

        # More complex memories → deeper reasoning
        combined_features = torch.cat([memory_complexity, input_complexity])
        depth = self.depth_predictor(combined_features)

        return depth.clamp(1, self.max_depth)
```

### 3. Latent Reasoning for Memory Consolidation
```python
class LatentMemoryConsolidation:
    def __init__(self):
        self.consolidation_reasoner = RecurrentLatentReasoning()

    def consolidate_memories(self, memory_bank):
        # Periodically reason over stored memories
        consolidated = []

        for memory_cluster in self.cluster_memories(memory_bank):
            # Deep reasoning to extract patterns
            reasoned_representation = self.consolidation_reasoner(
                memory_cluster,
                adaptive_depth=True
            )

            # Store consolidated knowledge
            consolidated.append(reasoned_representation)

        return consolidated
```

## Implementation Strategy for Titans

### Phase 1: Basic Integration
1. **Recurrent Reasoning Module**
   - Add recurrent blocks to Titans architecture
   - Start with fixed depth, move to adaptive

2. **Latent Space Processing**
   - Perform reasoning in Titans' hidden representations
   - No additional token generation overhead

### Phase 2: Memory-Reasoning Synergy
1. **Reasoning-Enhanced Storage**
   - Apply latent reasoning before storing in memory
   - Better quality representations in memory bank

2. **Depth-Adaptive Recall**
   - Use memory context to determine reasoning depth
   - More complex queries → deeper processing

### Phase 3: Advanced Features
1. **Memory Consolidation**
   - Periodic deep reasoning over stored memories
   - Extract higher-level patterns and insights

2. **Cross-Memory Reasoning**
   - Reason across multiple memory retrievals
   - Discover hidden connections

## Hyperparameters for Integration

```python
@dataclass
class LatentReasoningConfig:
    # Recurrent architecture
    max_reasoning_depth: int = 10
    reasoning_hidden_dim: int = 4096
    recurrent_type: str = "GRU"  # GRU, LSTM, or custom

    # Adaptive depth control
    use_adaptive_depth: bool = True
    depth_estimation_method: str = "learned"  # learned, heuristic, memory-based
    min_depth: int = 1
    convergence_threshold: float = 0.01

    # Memory integration
    reason_before_store: bool = True
    reason_after_recall: bool = True
    consolidation_interval: int = 1000  # steps

    # Training
    depth_regularization: float = 0.1  # encourage efficient depth use
    reasoning_dropout: float = 0.1

    # Efficiency
    early_stopping: bool = True
    max_reasoning_time_ms: float = 100  # limit test-time compute
```

## Research Questions

1. **Memory-Reasoning Interaction**: How does iterative latent reasoning affect memory storage quality and retrieval accuracy?

2. **Optimal Depth Strategies**: What determines the ideal reasoning depth for different types of content and memories?

3. **Consolidation Benefits**: Can periodic deep reasoning over memories improve long-term retention and generalization?

4. **Efficiency Trade-offs**: What's the optimal balance between reasoning depth and inference speed for real-world applications?

## Implementation Priority

**High Priority**:
- Basic recurrent reasoning module
- Integration with Titans hidden states
- Fixed-depth reasoning for initial testing

**Medium Priority**:
- Adaptive depth control
- Memory-guided depth estimation
- Reasoning-enhanced memory storage

**Future Work**:
- Memory consolidation through deep reasoning
- Cross-memory reasoning patterns
- Learned optimization of depth vs. quality trade-offs

## Key Insights for Titans

This paper provides a perfect complement to Titans' test-time learning approach:

1. **Both scale test-time compute** - Titans through memory updates, this through reasoning depth
2. **Both avoid token expansion** - Efficient computation in latent space
3. **Both improve with more compute** - But in different, complementary ways
4. **Natural synergy** - Deeper reasoning → better memories → better future reasoning

The combination could create a system that not only remembers (Titans) but also deeply understands (Latent Reasoning) at test time!
