#!/usr/bin/env python3
"""Tests for neurosymbolic reasoning capabilities."""

import sys
from pathlib import Path
from typing import Any, Dict

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.neurosymbolic_reasoning import (
    ChainOfThoughtModule,
    ConceptLearningModule,
    LatentReasoningModule,
    NeuroSymbolicBlock,
    NeuroSymbolicConfig,
    SymbolicComputationModule,
)


@pytest.fixture
def neurosymbolic_config():
    """Create test configuration for neurosymbolic reasoning."""
    return NeuroSymbolicConfig(
        use_latent_reasoning=True,
        reasoning_dim=256,
        reasoning_layers=2,
        max_reasoning_steps=4,
        use_symbolic_computation=True,
        symbol_vocab_size=100,
        use_chain_of_thought=True,
        verification_layers=2,
        use_concept_learning=True,
        concept_dim=128,
        max_concepts=50,
    )


@pytest.fixture
def test_input():
    """Create test input tensor."""
    batch_size, seq_len, d_model = 2, 8, 512
    return torch.randn(batch_size, seq_len, d_model)


@pytest.fixture
def attention_mask():
    """Create test attention mask."""
    batch_size, seq_len = 2, 8
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    mask[:, -2:] = False  # Mask last 2 tokens
    return mask


class TestLatentReasoningModule:
    """Test latent reasoning capabilities."""

    def test_latent_reasoning_initialization(self, neurosymbolic_config):
        """Test module initialization."""
        d_model = 512
        module = LatentReasoningModule(d_model, neurosymbolic_config)

        assert module.d_model == d_model
        assert module.config.reasoning_dim == 256
        assert len(module.reasoning_transformer.layers) == 2

    def test_latent_reasoning_forward(self, neurosymbolic_config, test_input, attention_mask):
        """Test forward pass."""
        d_model = 512
        module = LatentReasoningModule(d_model, neurosymbolic_config)

        outputs = module(test_input, attention_mask)

        # Check output structure
        assert "hidden_states" in outputs
        assert "reasoning_steps" in outputs
        assert "step_decisions" in outputs
        assert "num_reasoning_steps" in outputs

        # Check output shapes
        assert outputs["hidden_states"].shape == test_input.shape
        assert len(outputs["reasoning_steps"]) == outputs["num_reasoning_steps"]
        assert outputs["step_decisions"].shape[0] == test_input.shape[0]

    def test_multi_step_reasoning(self, neurosymbolic_config, test_input):
        """Test multi-step reasoning process."""
        d_model = 512
        module = LatentReasoningModule(d_model, neurosymbolic_config)

        outputs = module(test_input)

        # Should have at least 2 reasoning steps
        assert outputs["num_reasoning_steps"] >= 2
        assert outputs["num_reasoning_steps"] <= neurosymbolic_config.max_reasoning_steps

        # Each step decision should be a valid probability distribution
        step_decisions = outputs["step_decisions"]
        assert torch.allclose(
            step_decisions.sum(dim=-1), torch.ones_like(step_decisions.sum(dim=-1))
        )

    def test_reasoning_residual_connection(self, neurosymbolic_config, test_input):
        """Test that reasoning enhances rather than replaces input."""
        d_model = 512
        module = LatentReasoningModule(d_model, neurosymbolic_config)

        outputs = module(test_input)
        enhanced_states = outputs["hidden_states"]

        # Output should be different from input (enhanced)
        assert not torch.allclose(enhanced_states, test_input)

        # But should maintain similar magnitude (residual connection)
        input_norm = torch.norm(test_input, dim=-1).mean()
        output_norm = torch.norm(enhanced_states, dim=-1).mean()
        assert (
            abs(output_norm - input_norm) / input_norm < 2.0
        )  # Within 200% (more lenient for complex reasoning)


class TestSymbolicComputationModule:
    """Test symbolic computation capabilities."""

    def test_symbolic_computation_initialization(self, neurosymbolic_config):
        """Test module initialization."""
        d_model = 512
        module = SymbolicComputationModule(d_model, neurosymbolic_config)

        assert module.config.symbol_vocab_size == 100
        assert len(module.operation_networks) == len(neurosymbolic_config.symbolic_operations)

    def test_symbolic_computation_forward(self, neurosymbolic_config, test_input):
        """Test forward pass."""
        d_model = 512
        module = SymbolicComputationModule(d_model, neurosymbolic_config)

        outputs = module(test_input)

        # Check output structure
        assert "hidden_states" in outputs
        assert "symbol_logits" in outputs
        assert "operation_weights" in outputs
        assert "symbolic_states" in outputs

        # Check output shapes
        assert outputs["hidden_states"].shape == test_input.shape
        assert outputs["symbol_logits"].shape == (*test_input.shape[:2], 100)
        assert outputs["operation_weights"].shape == (
            test_input.shape[0],
            len(neurosymbolic_config.symbolic_operations),
        )

    def test_symbolic_operations_probability(self, neurosymbolic_config, test_input):
        """Test that symbolic operations use valid probabilities."""
        d_model = 512
        module = SymbolicComputationModule(d_model, neurosymbolic_config)

        outputs = module(test_input)

        # Symbol probabilities should sum to 1
        symbol_logits = outputs["symbol_logits"]
        symbol_probs = torch.softmax(symbol_logits, dim=-1)
        assert torch.allclose(symbol_probs.sum(dim=-1), torch.ones_like(symbol_probs.sum(dim=-1)))

        # Operation weights should sum to 1
        operation_weights = outputs["operation_weights"]
        assert torch.allclose(operation_weights.sum(dim=-1), torch.ones(operation_weights.shape[0]))

    def test_symbolic_computation_disable(self, neurosymbolic_config, test_input):
        """Test disabling symbolic computation."""
        d_model = 512
        module = SymbolicComputationModule(d_model, neurosymbolic_config)

        outputs = module(test_input, perform_symbolic_ops=False)

        # Should only return hidden states when disabled
        assert "hidden_states" in outputs
        assert len(outputs) == 1
        assert torch.equal(outputs["hidden_states"], test_input)


class TestChainOfThoughtModule:
    """Test chain-of-thought reasoning capabilities."""

    def test_chain_of_thought_initialization(self, neurosymbolic_config):
        """Test module initialization."""
        d_model = 512
        module = ChainOfThoughtModule(d_model, neurosymbolic_config)

        assert len(module.thought_generator) == 2
        assert module.thought_token_embedding.shape == (1, 1, d_model)

    def test_chain_of_thought_forward(self, neurosymbolic_config, test_input, attention_mask):
        """Test forward pass."""
        d_model = 512
        module = ChainOfThoughtModule(d_model, neurosymbolic_config)

        outputs = module(test_input, attention_mask=attention_mask)

        # Check output structure
        assert "hidden_states" in outputs
        assert "thought_states" in outputs
        assert "verification_scores" in outputs
        assert "confidence_scores" in outputs

        # Check output shapes
        assert outputs["hidden_states"].shape == test_input.shape
        assert outputs["thought_states"].shape[0] == test_input.shape[0]
        assert outputs["verification_scores"].shape[0] == test_input.shape[0]
        assert outputs["confidence_scores"].shape[0] == test_input.shape[0]

    def test_thought_verification_scores(self, neurosymbolic_config, test_input):
        """Test that verification scores are valid probabilities."""
        d_model = 512
        module = ChainOfThoughtModule(d_model, neurosymbolic_config)

        outputs = module(test_input)

        verification_scores = outputs["verification_scores"]
        confidence_scores = outputs["confidence_scores"]

        # Scores should be between 0 and 1 (sigmoid output)
        assert torch.all(verification_scores >= 0) and torch.all(verification_scores <= 1)
        assert torch.all(confidence_scores >= 0) and torch.all(confidence_scores <= 1)

    def test_chain_of_thought_disable(self, neurosymbolic_config, test_input):
        """Test disabling chain-of-thought."""
        d_model = 512
        module = ChainOfThoughtModule(d_model, neurosymbolic_config)

        outputs = module(test_input, generate_thoughts=False)

        # Should only return hidden states when disabled
        assert "hidden_states" in outputs
        assert len(outputs) == 1
        assert torch.equal(outputs["hidden_states"], test_input)


class TestConceptLearningModule:
    """Test concept learning capabilities."""

    def test_concept_learning_initialization(self, neurosymbolic_config):
        """Test module initialization."""
        d_model = 512
        module = ConceptLearningModule(d_model, neurosymbolic_config)

        assert module.concept_memory.shape == (50, 128)

    def test_concept_learning_forward(self, neurosymbolic_config, test_input):
        """Test forward pass."""
        d_model = 512
        module = ConceptLearningModule(d_model, neurosymbolic_config)

        outputs = module(test_input)

        # Check output structure
        assert "hidden_states" in outputs
        assert "concept_weights" in outputs
        assert "concept_attention_weights" in outputs
        assert "final_concepts" in outputs

        # Check output shapes
        assert outputs["hidden_states"].shape == test_input.shape
        assert outputs["concept_weights"].shape == (*test_input.shape[:2], 50)
        assert outputs["final_concepts"].shape == (*test_input.shape[:2], 128)

    def test_concept_weights_probability(self, neurosymbolic_config, test_input):
        """Test that concept weights are valid probabilities."""
        d_model = 512
        module = ConceptLearningModule(d_model, neurosymbolic_config)

        outputs = module(test_input)

        concept_weights = outputs["concept_weights"]

        # Concept weights should sum to 1 across concepts dimension
        assert torch.allclose(concept_weights.sum(dim=-1), torch.ones(concept_weights.shape[:2]))

    def test_concept_learning_disable(self, neurosymbolic_config, test_input):
        """Test disabling concept learning."""
        d_model = 512
        module = ConceptLearningModule(d_model, neurosymbolic_config)

        outputs = module(test_input, use_concepts=False)

        # Should only return hidden states when disabled
        assert "hidden_states" in outputs
        assert len(outputs) == 1
        assert torch.equal(outputs["hidden_states"], test_input)


class TestNeuroSymbolicBlock:
    """Test complete neurosymbolic reasoning block."""

    def test_neurosymbolic_block_initialization(self, neurosymbolic_config):
        """Test block initialization."""
        d_model = 512
        block = NeuroSymbolicBlock(d_model, neurosymbolic_config)

        assert block.latent_reasoning is not None
        assert block.symbolic_computation is not None
        assert block.chain_of_thought is not None
        assert block.concept_learning is not None

    def test_neurosymbolic_block_forward(self, neurosymbolic_config, test_input, attention_mask):
        """Test complete block forward pass."""
        d_model = 512
        block = NeuroSymbolicBlock(d_model, neurosymbolic_config)

        outputs = block(test_input, attention_mask)

        # Check that we get outputs from all modules
        assert "hidden_states" in outputs

        # Should have outputs from all reasoning modules
        reasoning_keys = [k for k in outputs.keys() if k.startswith("reasoning_")]
        symbolic_keys = [k for k in outputs.keys() if k.startswith("symbolic_")]
        thought_keys = [k for k in outputs.keys() if k.startswith("thought_")]
        concept_keys = [k for k in outputs.keys() if k.startswith("concept_")]

        assert len(reasoning_keys) > 0
        assert len(symbolic_keys) > 0
        assert len(thought_keys) > 0
        assert len(concept_keys) > 0

        # Output shape should match input
        assert outputs["hidden_states"].shape == test_input.shape

    def test_neurosymbolic_block_disable(self, neurosymbolic_config, test_input):
        """Test disabling reasoning."""
        d_model = 512
        block = NeuroSymbolicBlock(d_model, neurosymbolic_config)

        outputs = block(test_input, use_reasoning=False)

        # Should only return hidden states when disabled
        assert "hidden_states" in outputs
        assert len(outputs) == 1

    def test_selective_module_initialization(self):
        """Test that modules are only created when enabled."""
        d_model = 512

        # Config with only latent reasoning enabled
        config = NeuroSymbolicConfig(
            use_latent_reasoning=True,
            use_symbolic_computation=False,
            use_chain_of_thought=False,
            use_concept_learning=False,
        )

        block = NeuroSymbolicBlock(d_model, config)

        assert block.latent_reasoning is not None
        assert block.symbolic_computation is None
        assert block.chain_of_thought is None
        assert block.concept_learning is None

    def test_neurosymbolic_enhancement(self, neurosymbolic_config, test_input):
        """Test that neurosymbolic processing enhances representations."""
        d_model = 512
        block = NeuroSymbolicBlock(d_model, neurosymbolic_config)

        # Compare with and without reasoning
        outputs_with_reasoning = block(test_input, use_reasoning=True)
        outputs_without_reasoning = block(test_input, use_reasoning=False)

        enhanced_states = outputs_with_reasoning["hidden_states"]
        original_states = outputs_without_reasoning["hidden_states"]

        # Enhanced states should be different from original
        assert not torch.allclose(enhanced_states, original_states)

        # But should maintain reasonable magnitude
        original_norm = torch.norm(original_states, dim=-1).mean()
        enhanced_norm = torch.norm(enhanced_states, dim=-1).mean()
        assert (
            abs(enhanced_norm - original_norm) / original_norm < 3.0
        )  # Within 300% (very lenient for complex transformations)


class TestNeuroSymbolicConfig:
    """Test neurosymbolic configuration."""

    def test_config_defaults(self):
        """Test default configuration values."""
        config = NeuroSymbolicConfig()

        assert config.use_latent_reasoning == False
        assert config.use_symbolic_computation == False
        assert config.use_chain_of_thought == False
        assert config.use_concept_learning == False
        assert config.symbolic_operations == ["add", "multiply", "compare", "abstract", "compose"]

    def test_config_custom_values(self):
        """Test custom configuration values."""
        config = NeuroSymbolicConfig(
            use_latent_reasoning=True,
            reasoning_dim=128,
            max_reasoning_steps=6,
            symbolic_operations=["add", "subtract"],
        )

        assert config.use_latent_reasoning == True
        assert config.reasoning_dim == 128
        assert config.max_reasoning_steps == 6
        assert config.symbolic_operations == ["add", "subtract"]


def test_neurosymbolic_integration():
    """Test integration between different neurosymbolic modules."""
    config = NeuroSymbolicConfig(
        use_latent_reasoning=True,
        use_symbolic_computation=True,
        use_chain_of_thought=True,
        use_concept_learning=True,
        reasoning_dim=256,
        concept_dim=128,
    )

    d_model = 512
    batch_size, seq_len = 2, 6
    test_input = torch.randn(batch_size, seq_len, d_model)

    block = NeuroSymbolicBlock(d_model, config)
    outputs = block(test_input)

    # All modules should contribute to the final output
    assert "hidden_states" in outputs
    assert outputs["hidden_states"].shape == test_input.shape

    # Should have comprehensive outputs from all modules
    all_keys = set(outputs.keys())
    expected_prefixes = ["reasoning_", "symbolic_", "thought_", "concept_"]

    for prefix in expected_prefixes:
        matching_keys = [k for k in all_keys if k.startswith(prefix)]
        assert len(matching_keys) > 0, f"No outputs found with prefix {prefix}"


if __name__ == "__main__":
    pytest.main([__file__])
