"""
Memory Consolidation for Titans Model
=====================================

Implements methods to consolidate Titans memory banks back into model weights,
similar to how sleep consolidates memories in biological systems.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@dataclass
class ConsolidationConfig:
    """Configuration for memory consolidation"""

    # Consolidation parameters
    consolidation_rate: float = 0.01  # How much to blend memory into weights
    surprise_threshold: float = 0.7  # Only consolidate high-surprise memories
    batch_size: int = 32  # Batch size for consolidation
    num_iterations: int = 100  # Consolidation iterations

    # Protection parameters
    ewc_lambda: float = 1000.0  # Elastic Weight Consolidation strength
    max_weight_change: float = 0.1  # Maximum weight change per consolidation

    # Memory selection
    top_k_memories: int = 1000  # Select top-K most important memories
    recency_weight: float = 0.3  # Weight recent memories more


class MemoryConsolidator(nn.Module):
    """Consolidates Titans memory into model weights"""

    def __init__(self, model, memory_bank, config: ConsolidationConfig):
        super().__init__()
        self.model = model
        self.memory_bank = memory_bank
        self.config = config

        # Store original weights for EWC
        self.original_weights = {}
        for name, param in model.named_parameters():
            self.original_weights[name] = param.data.clone()

        # Fisher information for EWC (computed during training)
        self.fisher_information = {}
        self._compute_fisher_information()

    def _compute_fisher_information(self):
        """Estimate Fisher information matrix for EWC"""
        logger.info("Computing Fisher information for weight protection...")

        # Use a subset of memory for Fisher estimation
        sample_size = min(1000, self.memory_bank.current_size)

        for name, param in self.model.named_parameters():
            self.fisher_information[name] = torch.zeros_like(param.data)

        # Accumulate gradients to estimate Fisher
        self.model.eval()
        for i in range(sample_size):
            # Sample from memory
            memory_key = self.memory_bank.memory_keys[i]
            memory_value = self.memory_bank.memory_values[i]

            # Forward pass with memory
            self.model.zero_grad()

            # Simulate using this memory
            # (This is simplified - in practice, you'd run actual forward pass)
            loss = torch.sum(memory_value**2) * 0.001  # Dummy loss
            loss.backward()

            # Accumulate squared gradients
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    self.fisher_information[name] += param.grad.data**2

        # Average Fisher information
        for name in self.fisher_information:
            self.fisher_information[name] /= sample_size

    def select_memories_for_consolidation(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select important memories for consolidation"""
        logger.info(f"Selecting top {self.config.top_k_memories} memories for consolidation...")

        # Get surprise scores and timestamps
        surprise_scores = self.memory_bank.surprise_scores[: self.memory_bank.current_size]
        timestamps = torch.arange(self.memory_bank.current_size, dtype=torch.float32)

        # Compute importance scores (high surprise + recency)
        recency_scores = torch.exp(-0.001 * (self.memory_bank.current_size - timestamps))
        importance_scores = (
            1 - self.config.recency_weight
        ) * surprise_scores + self.config.recency_weight * recency_scores

        # Select top-K
        top_k = min(self.config.top_k_memories, self.memory_bank.current_size)
        top_indices = torch.topk(importance_scores, top_k).indices

        selected_keys = self.memory_bank.memory_keys[top_indices]
        selected_values = self.memory_bank.memory_values[top_indices]
        selected_surprises = surprise_scores[top_indices]

        return selected_keys, selected_values, selected_surprises

    def consolidate_into_attention(self):
        """Consolidate memory patterns into attention weights"""
        logger.info("Consolidating memory into attention weights...")

        (
            selected_keys,
            selected_values,
            selected_surprises,
        ) = self.select_memories_for_consolidation()

        # Find attention patterns in memories
        # Compute correlation between memory keys (what the model attended to)
        key_correlations = torch.matmul(selected_keys, selected_keys.transpose(0, 1))
        key_correlations = F.softmax(key_correlations / np.sqrt(selected_keys.size(-1)), dim=-1)

        # Extract dominant attention patterns
        # (In practice, you might use SVD or clustering here)
        dominant_patterns = key_correlations.mean(dim=0, keepdim=True)

        # Update attention weights to incorporate these patterns
        for name, param in self.model.named_parameters():
            if "attention" in name and "weight" in name:
                # Compute update based on memory patterns
                if param.shape[0] == selected_keys.shape[1]:  # Matching dimensions
                    # Create update that biases attention toward important patterns
                    update = torch.matmul(dominant_patterns.T, selected_keys)
                    update = update[: param.shape[0], : param.shape[1]]  # Ensure size match

                    # Scale update by consolidation rate
                    update = update * self.config.consolidation_rate

                    # Apply update with EWC protection
                    self._apply_protected_update(name, param, update)

    def consolidate_into_embeddings(self):
        """Consolidate frequently accessed patterns into embeddings"""
        logger.info("Consolidating memory into embeddings...")

        (
            selected_keys,
            selected_values,
            selected_surprises,
        ) = self.select_memories_for_consolidation()

        # Identify frequently accessed embedding patterns
        # (This is simplified - in practice, track actual token access patterns)

        if hasattr(self.model, "token_embedding"):
            embedding_layer = self.model.token_embedding

            # Compute average activation patterns for high-surprise memories
            avg_patterns = selected_values.mean(dim=0)

            # Update embeddings to better represent these patterns
            # Find closest embeddings to our memory patterns
            embedding_weight = embedding_layer.weight.data
            distances = torch.cdist(avg_patterns.unsqueeze(0), embedding_weight)
            closest_tokens = distances.argmin(dim=1)

            # Slightly adjust these embeddings toward memory patterns
            for idx in closest_tokens.unique():
                update_direction = avg_patterns - embedding_weight[idx]
                update = update_direction * self.config.consolidation_rate

                # Apply bounded update
                embedding_weight[idx] += torch.clamp(
                    update, -self.config.max_weight_change, self.config.max_weight_change
                )

    def consolidate_into_mlp(self):
        """Consolidate memory computations into MLP weights"""
        logger.info("Consolidating memory into MLP weights...")

        (
            selected_keys,
            selected_values,
            selected_surprises,
        ) = self.select_memories_for_consolidation()

        # Identify computation patterns in memory transformations
        # How are memory values typically transformed?

        for name, param in self.model.named_parameters():
            if "mlp" in name and "weight" in name:
                # Compute memory-based update
                if param.shape[1] == selected_values.shape[1]:  # Input dimension matches
                    # Learn transformation from values to outputs
                    # (Simplified - in practice, use actual model outputs)
                    transformation = (
                        torch.matmul(selected_values.T, selected_values) / selected_values.shape[0]
                    )

                    # Extract relevant submatrix
                    update = transformation[: param.shape[0], : param.shape[1]]
                    update = update * self.config.consolidation_rate

                    # Apply update with protection
                    self._apply_protected_update(name, param, update)

    def _apply_protected_update(self, param_name: str, param: nn.Parameter, update: torch.Tensor):
        """Apply weight update with EWC protection"""
        # Compute EWC penalty gradient
        ewc_gradient = (
            2
            * self.config.ewc_lambda
            * self.fisher_information[param_name]
            * (param.data - self.original_weights[param_name])
        )

        # Modify update to respect important weights
        protected_update = update - 0.1 * ewc_gradient

        # Bound the update
        protected_update = torch.clamp(
            protected_update, -self.config.max_weight_change, self.config.max_weight_change
        )

        # Apply update
        param.data += protected_update

    def full_consolidation(self, num_iterations: Optional[int] = None):
        """Perform full memory consolidation"""
        iterations = num_iterations or self.config.num_iterations

        logger.info(f"Starting full consolidation for {iterations} iterations...")

        for i in range(iterations):
            logger.info(f"Consolidation iteration {i+1}/{iterations}")

            # Consolidate into different parts of the model
            self.consolidate_into_attention()
            self.consolidate_into_embeddings()
            self.consolidate_into_mlp()

            # Reduce consolidation rate over iterations (annealing)
            self.config.consolidation_rate *= 0.95

        logger.info("Consolidation complete!")

    def measure_consolidation_effect(self) -> Dict[str, float]:
        """Measure how much the consolidation changed the model"""
        total_change = 0.0
        max_change = 0.0

        for name, param in self.model.named_parameters():
            if name in self.original_weights:
                change = (param.data - self.original_weights[name]).abs()
                total_change += change.sum().item()
                max_change = max(max_change, change.max().item())

        num_params = sum(p.numel() for p in self.model.parameters())

        return {
            "average_weight_change": total_change / num_params,
            "max_weight_change": max_change,
            "consolidation_rate_final": self.config.consolidation_rate,
        }


def consolidate_memory_to_weights(model, memory_bank, config: Optional[ConsolidationConfig] = None):
    """Main entry point for memory consolidation"""
    if config is None:
        config = ConsolidationConfig()

    consolidator = MemoryConsolidator(model, memory_bank, config)

    # Perform consolidation
    consolidator.full_consolidation()

    # Report results
    stats = consolidator.measure_consolidation_effect()
    logger.info(f"Consolidation stats: {stats}")

    return model, stats


# Example usage for sleep-like consolidation
def sleep_consolidation(model, memory_bank, sleep_cycles: int = 5):
    """Simulate sleep-like memory consolidation"""
    logger.info(f"Beginning sleep consolidation for {sleep_cycles} cycles...")

    for cycle in range(sleep_cycles):
        logger.info(f"Sleep cycle {cycle+1}/{sleep_cycles}")

        # Different consolidation strategies for different "sleep phases"
        if cycle % 2 == 0:
            # "REM sleep" - more creative consolidation
            config = ConsolidationConfig(
                consolidation_rate=0.02,
                surprise_threshold=0.5,  # Include more memories
                top_k_memories=2000,
            )
        else:
            # "Deep sleep" - conservative consolidation
            config = ConsolidationConfig(
                consolidation_rate=0.005,
                surprise_threshold=0.8,  # Only highest surprises
                top_k_memories=500,
            )

        model, stats = consolidate_memory_to_weights(model, memory_bank, config)

        # Clear some memory after consolidation (forgetting)
        if cycle < sleep_cycles - 1:
            memory_bank.forget_old_memories(keep_fraction=0.7)

    logger.info("Sleep consolidation complete!")
    return model


if __name__ == "__main__":
    # Test with dummy model and memory
    from titans_memory import TitansMemoryBank, TitansMemoryConfig, TitansModel

    config = TitansMemoryConfig()
    model = TitansModel(config)
    memory_bank = model.memory_bank

    # Simulate some memory accumulation
    for i in range(1000):
        # Fake memory entries
        memory_bank.memory_keys[i] = torch.randn(config.memory_key_size)
        memory_bank.memory_values[i] = torch.randn(config.memory_value_size)
        memory_bank.surprise_scores[i] = torch.rand(1).item()

    memory_bank.current_size = 1000

    # Perform consolidation
    model = sleep_consolidation(model, memory_bank, sleep_cycles=3)

    print("Consolidation test complete!")
