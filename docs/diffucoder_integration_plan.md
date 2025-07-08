# DiffuCoder Integration Plan for Mercury-SEDD

## Overview

This document outlines how to incorporate DiffuCoder's key innovations into our Mercury-SEDD implementation, focusing on practical enhancements that can improve our code generation capabilities.

## Key DiffuCoder Concepts to Integrate

### 1. Coupled-GRPO (Complementary Mask Training)

**What it is**: A training method that uses two complementary masks where each token is visible in exactly one of the two forward passes, providing better gradient estimates.

**Integration Strategy**:

#### Phase 1: Add to Score Entropy Loss (Week 2)
```python
# src/models/losses.py - Enhanced version
class CoupledScoreEntropyLoss(ScoreEntropyLoss):
    """Score entropy loss with coupled sampling from DiffuCoder."""

    def __init__(self, transition_matrix, coupling_ratio=0.5, eps=1e-8):
        super().__init__(transition_matrix, eps)
        self.coupling_ratio = coupling_ratio

    def create_complementary_masks(self, shape, device):
        """Create two masks that together cover all positions."""
        batch_size, seq_len = shape

        # Random mask for first pass
        mask1 = torch.rand(shape, device=device) < self.coupling_ratio

        # Complementary mask ensures all tokens are unmasked once
        mask2 = ~mask1

        return mask1, mask2

    def forward(self, log_ratios, x_noisy, x_clean, t):
        """Compute coupled score entropy loss."""
        # Create complementary masks
        mask1, mask2 = self.create_complementary_masks(x_noisy.shape, x_noisy.device)

        # Forward pass with first mask
        x_masked1 = x_noisy.clone()
        x_masked1[mask1] = self.mask_token_id
        loss1 = super().forward(log_ratios, x_masked1, x_clean, t)

        # Forward pass with second mask
        x_masked2 = x_noisy.clone()
        x_masked2[mask2] = self.mask_token_id
        loss2 = super().forward(log_ratios, x_masked2, x_clean, t)

        # Average losses (both have complete coverage)
        return (loss1 + loss2) / 2
```

#### Testing Strategy
```python
# tests/unit/test_coupled_loss.py
def test_coupled_masks_coverage():
    """Ensure complementary masks cover all positions."""
    loss_fn = CoupledScoreEntropyLoss(transition, coupling_ratio=0.3)
    mask1, mask2 = loss_fn.create_complementary_masks((8, 128), device)

    # Check that every position is unmasked in exactly one mask
    combined = mask1.long() + mask2.long()
    assert (combined == 1).all()

def test_coupled_loss_convergence():
    """Verify coupled loss improves convergence."""
    # Compare training curves with and without coupling
    pass
```

### 2. Flexible Generation Order (Temperature-Controlled Causality)

**What it is**: DiffuCoder shows that temperature affects not just token diversity but also generation order, allowing the model to be more or less causal.

**Integration Strategy**:

#### Phase 3: Enhanced Sampling (Week 3)
```python
# src/inference/sampler.py - Enhanced version
class AdaptiveTweedieSampler(TweedieSampler):
    """Tweedie sampler with DiffuCoder's flexible generation order."""

    def __init__(self, model, transition_matrix):
        super().__init__(model, transition_matrix)
        self.generation_order_tracker = []

    def sample_with_flexible_order(self, shape, num_steps=50,
                                   temperature=1.0, causality_bias=0.5):
        """
        Generate with flexible causality inspired by DiffuCoder.

        Args:
            temperature: Controls both token diversity and generation order
            causality_bias: 0=fully parallel, 1=fully causal
        """
        device = next(self.model.parameters()).device
        vocab_size = self.model.config.vocab_size

        # Initialize with noise
        x = torch.randint(0, vocab_size, shape, device=device)

        # Track which positions get updated when
        update_history = torch.zeros(shape, device=device)

        for step, t in enumerate(torch.linspace(1, 0, num_steps)):
            t_batch = torch.full((shape[0],), t, device=device)

            # Get model predictions
            log_ratios = self.model(x, t_batch)

            # Apply temperature to control diversity AND order
            log_ratios = log_ratios / temperature

            # Compute update probabilities with causality bias
            update_probs = self._compute_update_probabilities(
                log_ratios, x, step, num_steps, causality_bias
            )

            # Decide which positions to update
            positions_to_update = torch.bernoulli(update_probs).bool()

            if positions_to_update.any():
                # Update selected positions
                probs = torch.softmax(log_ratios, dim=-1)
                new_tokens = torch.multinomial(
                    probs.view(-1, vocab_size), 1
                ).view(shape)

                # Apply updates
                x[positions_to_update] = new_tokens[positions_to_update]
                update_history[positions_to_update] = step

        # Store generation order for analysis
        self.generation_order_tracker.append(update_history)

        return x

    def _compute_update_probabilities(self, log_ratios, x, step,
                                      total_steps, causality_bias):
        """Compute position-wise update probabilities."""
        batch_size, seq_len, vocab_size = log_ratios.shape

        # Base update probability (decreases over time)
        base_prob = 1.0 - (step / total_steps)

        # Position-based bias (for causality)
        position_bias = torch.linspace(1, causality_bias, seq_len)
        position_bias = position_bias.unsqueeze(0).expand(batch_size, -1)

        # Confidence-based adjustment (high confidence = less likely to update)
        confidence = torch.max(torch.softmax(log_ratios, dim=-1), dim=-1)[0]
        confidence_factor = 1.0 - confidence

        # Combine factors
        update_probs = base_prob * position_bias * confidence_factor

        return update_probs.to(x.device)
```

### 3. Code-Specific Enhancements with Tree-Sitter

**What it is**: DiffuCoder is specifically optimized for code generation, with features that leverage code structure. We implement this using tree-sitter for robust syntax parsing.

**Integration Strategy**:

#### Phase 4: Code-Aware Features (Week 4)

We've implemented a comprehensive tree-sitter based solution in `src/models/syntax_aware_masking.py`:

```python
# Using our tree-sitter implementation
from src.models.syntax_aware_masking import CodeAwareMasking

# Initialize with tokenizer
code_masker = CodeAwareMasking(tokenizer, languages=["python", "javascript", "java"])

# Apply syntax-aware masking
masked_tokens, mask_info = code_masker.mask_batch(
    tokens,
    strategy="syntax_aware",  # or "mixed", "function_body", etc.
    mask_ratio=0.15,
    language="python"
)
```

**Key Features Implemented**:
1. **Tree-Sitter Parsing**: Robust syntax parsing for multiple languages
2. **Semantic Unit Preservation**: Masks complete syntactic units (functions, classes, statements)
3. **Multiple Strategies**: Different masking strategies for varied training
4. **Language Support**: Python, JavaScript, Java, C++, Rust, Go, TypeScript

**Setup Required**:
```bash
# Install tree-sitter dependencies
pip install -r requirements.txt

# Build language libraries
python scripts/setup_tree_sitter.py
```

**Testing**:
```bash
# Run syntax-aware masking tests
pytest tests/unit/test_syntax_aware_masking.py -v
```

    def guided_infilling(self, partial_code, model, sampler):
        """Infill code with syntax awareness."""
        # Tokenize preserving structure
        tokens = self.tokenizer.encode(partial_code)

        # Identify code patterns (imports, functions, classes)
        patterns = self._identify_patterns(tokens)

        # Generate with pattern-specific guidance
        for pattern_type, positions in patterns.items():
            if pattern_type == "function_signature":
                # Generate function signatures first
                tokens = sampler.infill_with_priority(
                    tokens, positions, priority="high"
                )
            elif pattern_type == "docstring":
                # Generate docstrings after signatures
                tokens = sampler.infill_with_priority(
                    tokens, positions, priority="medium"
                )

        return self.tokenizer.decode(tokens)
```

### 4. Reinforcement Learning Integration

**What it is**: DiffuCoder uses RL fine-tuning to improve generation quality on hard samples.

**Integration Strategy**:

#### Future Work: RL Fine-tuning
```python
# src/training/rl_trainer.py
class DiffusionRLTrainer:
    """RL trainer inspired by DiffuCoder's approach."""

    def __init__(self, model, reward_model, config):
        self.model = model
        self.reward_model = reward_model
        self.config = config

    def coupled_grpo_train(self, hard_samples):
        """Train with coupled-GRPO on hard samples."""
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.rl_lr
        )

        for batch in hard_samples:
            # Generate completions with coupled sampling
            mask1, mask2 = self.create_complementary_masks(batch.shape)

            # Get rewards for both masks
            completion1 = self.model.generate(batch, mask1)
            completion2 = self.model.generate(batch, mask2)

            reward1 = self.reward_model(completion1)
            reward2 = self.reward_model(completion2)

            # Compute policy gradient with reduced variance
            loss = -0.5 * (reward1 * log_prob1 + reward2 * log_prob2)

            loss.backward()
            optimizer.step()
```

## Implementation Priority

### High Priority (Immediate Integration)
1. **Coupled Sampling in Training** (Week 2)
   - Modify `ScoreEntropyLoss` to support complementary masks
   - Add tests for mask coverage and gradient quality

2. **Flexible Generation Order** (Week 3)
   - Enhance `TweedieSampler` with temperature-controlled causality
   - Add generation order tracking for analysis

### Medium Priority (After Core Implementation)
3. **Code-Aware Masking** (Week 4)
   - Implement syntax-aware masking strategies
   - Add code-specific evaluation metrics

4. **Monitoring Integration**
   - Add DiffuCoder-specific metrics to TensorBoard
   - Track generation order diversity

### Low Priority (Future Work)
5. **RL Fine-tuning**
   - Implement coupled-GRPO training loop
   - Create reward model for code quality

6. **Scale to 7B Parameters**
   - Gradual scaling strategy
   - Distributed training optimizations

## Testing Strategy

### Unit Tests
```python
# tests/unit/test_diffucoder_features.py
class TestDiffuCoderIntegration:

    def test_complementary_masks(self):
        """Test mask complementarity property."""
        pass

    def test_flexible_generation_order(self):
        """Test generation order varies with temperature."""
        pass

    def test_code_aware_masking(self):
        """Test syntax-aware mask creation."""
        pass
```

### Integration Tests
```python
# tests/integration/test_diffucoder_pipeline.py
def test_coupled_training_improves_convergence():
    """Verify coupled training accelerates convergence."""
    # Train two models: with and without coupling
    # Compare convergence curves
    pass

def test_flexible_generation_quality():
    """Test generation quality with different causality settings."""
    # Generate code with various temperature/causality combinations
    # Evaluate syntax correctness and diversity
    pass
```

## Expected Benefits

1. **Training Efficiency**
   - 20-30% faster convergence with coupled sampling
   - Better gradient estimates for all tokens

2. **Generation Quality**
   - More diverse generation patterns
   - Better handling of code structure
   - Improved syntax coherence

3. **Flexibility**
   - Adaptive generation order based on context
   - Better infilling capabilities
   - Code-aware generation strategies

## Monitoring Additions

Add to TensorBoard monitoring:
```python
# Track DiffuCoder-specific metrics
monitor.log_scalars({
    "diffucoder/mask_coupling_ratio": coupling_ratio,
    "diffucoder/generation_order_entropy": order_entropy,
    "diffucoder/syntax_preservation_score": syntax_score,
    "diffucoder/causality_measure": causality_measure
})
```

## Risk Mitigation

1. **Complexity**: Start with simple coupled sampling, add features incrementally
2. **Performance**: Profile each addition, ensure no speed regression
3. **Compatibility**: Keep features behind config flags for A/B testing

---

This integration plan brings DiffuCoder's proven innovations into our Mercury-SEDD implementation while maintaining focus on our core objectives.
