"""
Integrated Titans Memory Module for Mnemosyne

Combines persistent memory with test-time learning capabilities.
Designed to work seamlessly with the diffusion model architecture.
"""

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mnemosyne_rl_memory import RLMemoryConfig, RLMemoryController


@dataclass
class IntegratedTitansConfig:
    """Configuration for integrated Mnemosyne memory system."""

    # Memory dimensions
    memory_capacity: int = 100000
    memory_dim: int = 768
    memory_heads: int = 8

    # Neural memory architecture
    use_neural_memory: bool = True
    memory_layers: int = 2
    memory_mlp_ratio: float = 4.0

    # Test-time learning
    enable_test_time_learning: bool = True
    test_time_lr: float = 0.01
    test_time_steps: int = 1

    # Memory management
    memory_threshold: float = 0.5  # Surprise threshold for storage
    memory_decay_rate: float = 0.99  # Exponential decay for old memories
    consolidation_interval: int = 1000  # Steps between consolidations

    # RL memory controller
    use_rl_controller: bool = False
    rl_config: Optional[RLMemoryConfig] = None

    # Preconditioning
    use_memory_preconditioning: bool = False
    pretrain_steps: int = 10000

    # Efficiency settings
    use_compressed_memory: bool = True
    compression_ratio: float = 0.5
    use_hierarchical_memory: bool = False
    hierarchy_levels: int = 3

    def __post_init__(self):
        if self.use_rl_controller and self.rl_config is None:
            self.rl_config = RLMemoryConfig(use_rl_memory_controller=True)


class NeuralMemoryBank(nn.Module):
    """
    Neural memory bank that can be updated at test time.
    Inspired by Titans paper's persistent memory approach.
    """

    def __init__(self, config: IntegratedTitansConfig):
        super().__init__()
        self.config = config

        # Memory storage
        self.register_buffer("memory_keys", torch.zeros(0, config.memory_dim))
        self.register_buffer("memory_values", torch.zeros(0, config.memory_dim))
        self.register_buffer("memory_timestamps", torch.zeros(0, dtype=torch.long))
        self.register_buffer("memory_importance", torch.zeros(0))

        # Memory projection layers
        self.key_proj = nn.Linear(config.memory_dim, config.memory_dim)
        self.value_proj = nn.Linear(config.memory_dim, config.memory_dim)
        self.query_proj = nn.Linear(config.memory_dim, config.memory_dim)

        # Memory update network (for test-time learning)
        if config.enable_test_time_learning:
            self.memory_updater = nn.Sequential(
                nn.Linear(config.memory_dim * 2, config.memory_dim * 4),
                nn.GELU(),
                nn.LayerNorm(config.memory_dim * 4),
                nn.Linear(config.memory_dim * 4, config.memory_dim),
                nn.Tanh(),
            )

            # Test-time optimizer will be created when needed
            self.test_time_optimizer = None

        # Compression layers
        if config.use_compressed_memory:
            compressed_dim = int(config.memory_dim * config.compression_ratio)
            self.compressor = nn.Linear(config.memory_dim, compressed_dim)
            self.decompressor = nn.Linear(compressed_dim, config.memory_dim)

        # Current timestep
        self.register_buffer("current_timestep", torch.tensor(0, dtype=torch.long))

    def add_memory(self, key: torch.Tensor, value: torch.Tensor, importance: float = 1.0):
        """Add a new memory to the bank."""
        # Project key and value
        key = self.key_proj(key)
        value = self.value_proj(value)

        # Compress if enabled
        if self.config.use_compressed_memory:
            key = self.decompressor(self.compressor(key))
            value = self.decompressor(self.compressor(value))

        # Add to memory bank
        self.memory_keys = torch.cat([self.memory_keys, key.unsqueeze(0)], dim=0)
        self.memory_values = torch.cat([self.memory_values, value.unsqueeze(0)], dim=0)
        self.memory_timestamps = torch.cat(
            [self.memory_timestamps, self.current_timestep.unsqueeze(0)], dim=0
        )
        self.memory_importance = torch.cat(
            [self.memory_importance, torch.tensor([importance], device=key.device)], dim=0
        )

        # Manage capacity
        if len(self.memory_keys) > self.config.memory_capacity:
            self._consolidate_memories()

    def query_memory(self, queries: torch.Tensor, k: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Query the memory bank.

        Args:
            queries: Query vectors [batch_size, seq_len, memory_dim]
            k: Number of memories to retrieve

        Returns:
            retrieved_values: Retrieved memory values
            attention_weights: Attention weights over memories
        """
        if len(self.memory_keys) == 0:
            # No memories yet
            batch_size, seq_len = queries.shape[:2]
            return (
                torch.zeros(batch_size, seq_len, k, self.config.memory_dim, device=queries.device),
                torch.zeros(batch_size, seq_len, k, device=queries.device),
            )

        # Project queries
        queries = self.query_proj(queries)  # [batch, seq, dim]

        # Compute attention scores
        scores = torch.matmul(queries, self.memory_keys.T)  # [batch, seq, num_memories]

        # Apply temporal decay
        time_diff = self.current_timestep - self.memory_timestamps
        decay = self.config.memory_decay_rate ** time_diff.float()
        scores = scores * decay.unsqueeze(0).unsqueeze(0)

        # Apply importance weighting
        scores = scores * self.memory_importance.unsqueeze(0).unsqueeze(0)

        # Get top-k memories
        k = min(k, len(self.memory_keys))
        topk_scores, topk_indices = torch.topk(scores, k, dim=-1)

        # Retrieve values
        batch_size, seq_len = queries.shape[:2]
        topk_indices_flat = topk_indices.view(-1)
        retrieved_values_flat = self.memory_values[topk_indices_flat]
        retrieved_values = retrieved_values_flat.view(batch_size, seq_len, k, -1)

        # Compute attention weights
        attention_weights = F.softmax(topk_scores, dim=-1)

        return retrieved_values, attention_weights

    def update_at_test_time(self, hidden_states: torch.Tensor, loss: Optional[torch.Tensor] = None):
        """
        Update memory using test-time learning.
        This is the key innovation from Titans - learning during inference.
        """
        if not self.config.enable_test_time_learning or len(self.memory_keys) == 0:
            return

        # Initialize optimizer if needed
        if self.test_time_optimizer is None:
            self.test_time_optimizer = torch.optim.SGD(
                self.memory_updater.parameters(), lr=self.config.test_time_lr
            )

        # Query current memories
        retrieved_values, attention_weights = self.query_memory(hidden_states, k=5)

        # Compute memory update
        # Aggregate retrieved memories
        aggregated_memory = (retrieved_values * attention_weights.unsqueeze(-1)).sum(dim=2)

        # Concatenate with current hidden states
        combined = torch.cat([hidden_states, aggregated_memory], dim=-1)

        # Generate memory updates
        memory_delta = self.memory_updater(combined.mean(dim=1))  # Average over sequence

        # Update memories based on attention
        # (Update most attended memories)
        top_indices = attention_weights.mean(dim=(0, 1)).argmax()
        self.memory_values[top_indices] = self.memory_values[top_indices] + 0.1 * memory_delta

        # If loss is provided, use it to guide updates
        if loss is not None:
            self.test_time_optimizer.zero_grad()
            loss.backward(retain_graph=True)
            self.test_time_optimizer.step()

    def _consolidate_memories(self):
        """Consolidate memories when capacity is exceeded."""
        # Sort by importance and recency
        recency_scores = 1.0 / (self.current_timestep - self.memory_timestamps + 1).float()
        combined_scores = self.memory_importance * recency_scores

        # Keep top memories
        keep_indices = combined_scores.topk(int(self.config.memory_capacity * 0.9)).indices

        self.memory_keys = self.memory_keys[keep_indices]
        self.memory_values = self.memory_values[keep_indices]
        self.memory_timestamps = self.memory_timestamps[keep_indices]
        self.memory_importance = self.memory_importance[keep_indices]

    def step(self):
        """Increment timestep."""
        self.current_timestep += 1


class MnemosyneMemoryLayer(nn.Module):
    """
    A transformer layer enhanced with Mnemosyne memory.
    Can be inserted into existing transformer architectures.
    """

    def __init__(self, config: IntegratedTitansConfig):
        super().__init__()
        self.config = config

        # Memory bank
        self.memory_bank = NeuralMemoryBank(config)

        # RL controller (optional)
        if config.use_rl_controller:
            self.rl_controller = RLMemoryController(
                config.rl_config,
                config.memory_dim,
                torch.device("cpu"),  # Will be moved to correct device
            )
        else:
            self.rl_controller = None

        # Cross-attention for memory integration
        self.memory_attention = nn.MultiheadAttention(
            embed_dim=config.memory_dim,
            num_heads=config.memory_heads,
            dropout=0.1,
            batch_first=True,
        )

        # Gating mechanism for memory integration
        self.memory_gate = nn.Sequential(
            nn.Linear(config.memory_dim * 2, config.memory_dim), nn.Sigmoid()
        )

        # Layer norm
        self.layer_norm = nn.LayerNorm(config.memory_dim)

        # Surprise computation
        self.surprise_projector = nn.Linear(config.memory_dim, 1)

    def forward(
        self, hidden_states: torch.Tensor, training: bool = True, return_memory_info: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with memory integration.

        Args:
            hidden_states: Input hidden states [batch_size, seq_len, hidden_dim]
            training: Whether in training mode
            return_memory_info: Whether to return detailed memory information

        Returns:
            Dictionary containing:
                - hidden_states: Updated hidden states
                - memory_info: Optional detailed memory information
        """
        batch_size, seq_len, hidden_dim = hidden_states.shape

        # Compute surprise scores for current input
        surprise_scores = torch.sigmoid(self.surprise_projector(hidden_states).squeeze(-1))
        avg_surprise = surprise_scores.mean()

        # Decide whether to store in memory
        if training or self.config.enable_test_time_learning:
            if self.rl_controller is not None:
                # Use RL controller to decide
                memory_stats = {
                    "usage_ratio": torch.tensor(
                        len(self.memory_bank.memory_keys) / self.config.memory_capacity
                    ),
                    "recent_recall_rate": torch.tensor(0.5),  # Placeholder
                    "avg_memory_age": torch.tensor(100.0),
                    "semantic_diversity": torch.tensor(0.5),
                    "time_since_last_store": torch.tensor(10.0),
                }

                action, importance, info = self.rl_controller.decide(
                    hidden_states, avg_surprise, memory_stats, training=training
                )

                # Execute action
                if action.startswith("store"):
                    # Store the most surprising position
                    max_surprise_idx = surprise_scores.mean(dim=0).argmax()
                    key_value = hidden_states[:, max_surprise_idx].mean(dim=0)
                    self.memory_bank.add_memory(key_value, key_value, importance)
            else:
                # Simple threshold-based storage
                if avg_surprise > self.config.memory_threshold:
                    # Store the most surprising position
                    max_surprise_idx = surprise_scores.mean(dim=0).argmax()
                    key_value = hidden_states[:, max_surprise_idx].mean(dim=0)
                    self.memory_bank.add_memory(key_value, key_value, avg_surprise.item())

        # Query memory
        retrieved_values, attention_weights = self.memory_bank.query_memory(hidden_states, k=10)

        # Aggregate retrieved memories
        if len(retrieved_values.shape) == 4:  # Has memories
            aggregated_memory = (retrieved_values * attention_weights.unsqueeze(-1)).sum(dim=2)
        else:
            aggregated_memory = torch.zeros_like(hidden_states)

        # Cross-attention with memory
        attended_memory, _ = self.memory_attention(
            hidden_states, aggregated_memory, aggregated_memory
        )

        # Gated integration
        gate = self.memory_gate(torch.cat([hidden_states, attended_memory], dim=-1))
        updated_hidden = hidden_states + gate * attended_memory
        updated_hidden = self.layer_norm(updated_hidden)

        # Test-time learning
        if self.config.enable_test_time_learning and not training:
            self.memory_bank.update_at_test_time(hidden_states)

        # Step memory bank
        self.memory_bank.step()

        # Prepare output
        output = {"hidden_states": updated_hidden}

        if return_memory_info:
            output["memory_info"] = {
                "num_memories": len(self.memory_bank.memory_keys),
                "avg_surprise": avg_surprise.item(),
                "memory_usage": len(self.memory_bank.memory_keys) / self.config.memory_capacity,
                "avg_attention": attention_weights.mean().item()
                if attention_weights.numel() > 0
                else 0.0,
            }

        return output


class HierarchicalTitansMemory(nn.Module):
    """
    Hierarchical memory system for handling different time scales.
    Short-term, medium-term, and long-term memories.
    """

    def __init__(self, config: IntegratedTitansConfig):
        super().__init__()
        self.config = config

        if not config.use_hierarchical_memory:
            # Single memory layer
            self.memory_layers = nn.ModuleList([MnemosyneMemoryLayer(config)])
        else:
            # Multiple memory layers for different time scales
            self.memory_layers = nn.ModuleList()

            for level in range(config.hierarchy_levels):
                # Adjust config for each level
                level_config = IntegratedTitansConfig(
                    memory_capacity=config.memory_capacity // (2**level),
                    memory_dim=config.memory_dim,
                    memory_heads=config.memory_heads,
                    memory_threshold=config.memory_threshold * (1.5**level),
                    memory_decay_rate=config.memory_decay_rate ** (0.5**level),
                    enable_test_time_learning=config.enable_test_time_learning,
                    use_rl_controller=config.use_rl_controller and level == 0,
                    rl_config=config.rl_config if level == 0 else None,
                )
                self.memory_layers.append(MnemosyneMemoryLayer(level_config))

        # Aggregation layer
        if config.use_hierarchical_memory:
            self.aggregator = nn.Linear(
                config.memory_dim * config.hierarchy_levels, config.memory_dim
            )

    def forward(
        self, hidden_states: torch.Tensor, training: bool = True, return_memory_info: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through hierarchical memory."""
        all_outputs = []
        all_memory_info = []

        current_hidden = hidden_states

        for layer in self.memory_layers:
            output = layer(current_hidden, training, return_memory_info)
            all_outputs.append(output["hidden_states"])
            if return_memory_info:
                all_memory_info.append(output["memory_info"])
            current_hidden = output["hidden_states"]

        # Aggregate if hierarchical
        if self.config.use_hierarchical_memory and len(self.memory_layers) > 1:
            concatenated = torch.cat(all_outputs, dim=-1)
            final_hidden = self.aggregator(concatenated)
        else:
            final_hidden = all_outputs[-1]

        result = {"hidden_states": final_hidden}

        if return_memory_info:
            # Aggregate memory info
            result["memory_info"] = {
                "levels": all_memory_info,
                "total_memories": sum(info["num_memories"] for info in all_memory_info),
                "avg_surprise": np.mean([info["avg_surprise"] for info in all_memory_info]),
            }

        return result


# Factory function for easy integration
def create_titans_memory_layer(
    memory_dim: int = 768,
    use_rl: bool = False,
    enable_test_time: bool = True,
    hierarchical: bool = False,
) -> nn.Module:
    """
    Create a Mnemosyne memory layer with sensible defaults.

    Args:
        memory_dim: Dimension of memory vectors
        use_rl: Whether to use RL-based memory controller
        enable_test_time: Whether to enable test-time learning
        hierarchical: Whether to use hierarchical memory

    Returns:
        Memory module ready for integration
    """
    config = IntegratedTitansConfig(
        memory_dim=memory_dim,
        use_rl_controller=use_rl,
        enable_test_time_learning=enable_test_time,
        use_hierarchical_memory=hierarchical,
    )

    if hierarchical:
        return HierarchicalTitansMemory(config)
    else:
        return MnemosyneMemoryLayer(config)


# Example usage
if __name__ == "__main__":
    # Test basic memory layer
    memory_layer = create_titans_memory_layer(memory_dim=768, use_rl=True, enable_test_time=True)

    # Test forward pass
    batch_size, seq_len, hidden_dim = 2, 128, 768
    hidden_states = torch.randn(batch_size, seq_len, hidden_dim)

    output = memory_layer(hidden_states, training=True, return_memory_info=True)
    print(f"Output shape: {output['hidden_states'].shape}")
    print(f"Memory info: {output['memory_info']}")

    # Test hierarchical memory
    hierarchical_memory = create_titans_memory_layer(memory_dim=768, hierarchical=True)

    output = hierarchical_memory(hidden_states, training=True, return_memory_info=True)
    print(f"\nHierarchical output shape: {output['hidden_states'].shape}")
    print(f"Hierarchical memory info: {output['memory_info']}")
