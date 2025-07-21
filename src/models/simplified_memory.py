"""
Simplified Neural Memory Module

A streamlined implementation of the Mnemosyne memory system with reduced complexity
while maintaining core functionality.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config.simplified_surprise_config import SimplifiedMnemosyneConfig, SimplifiedSurpriseConfig
from ..utils import DeviceManager


@dataclass
class SimpleMemoryState:
    """Simplified memory state container."""

    storage: torch.Tensor  # [batch, capacity, memory_dim]
    importance: torch.Tensor  # [batch, capacity]
    usage_count: torch.Tensor  # [batch] - number of used slots
    current_position: torch.Tensor  # [batch] - write position


class SimplifiedMemoryModule(nn.Module):
    """
    Simplified Mnemosyne-style memory with streamlined surprise detection.

    Key simplifications:
    - Single surprise threshold with dynamic adjustment
    - Unified surprise computation method
    - Simplified decay mechanism
    - Cleaner integration options
    """

    def __init__(self, config: SimplifiedMnemosyneConfig):
        super().__init__()
        self.config = config
        self.surprise_config = config.surprise_config

        # Core networks
        self.memory_encoder = self._build_encoder()
        self.surprise_net = self._build_surprise_net()
        self.query_projection = nn.Linear(config.model_dim, config.memory_dim)

        # Integration layers based on method
        if config.memory_integration == "gate":
            self.integration_gate = nn.Sequential(
                nn.Linear(config.model_dim + config.memory_dim, config.model_dim),
                nn.LayerNorm(config.model_dim),
                nn.Sigmoid(),
            )
        elif config.memory_integration == "add":
            self.memory_projection = nn.Linear(config.memory_dim, config.model_dim)

        # Running statistics for adaptation
        if self.surprise_config.enable_adaptation:
            self.register_buffer("running_surprise_mean", torch.tensor(0.5))
            self.register_buffer("running_surprise_std", torch.tensor(0.1))

    def _build_encoder(self) -> nn.Module:
        """Build simplified memory encoder."""
        layers = []
        for _ in range(self.config.memory_layers):
            layers.extend(
                [
                    nn.Linear(self.config.memory_dim, self.config.memory_dim),
                    nn.LayerNorm(self.config.memory_dim),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                ]
            )
        return nn.Sequential(*layers)

    def _build_surprise_net(self) -> nn.Module:
        """Build unified surprise detection network."""
        return nn.Sequential(
            nn.Linear(self.config.model_dim, self.config.memory_dim),
            nn.ReLU(),
            nn.Linear(self.config.memory_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def initialize_memory(self, batch_size: int, device: torch.device) -> SimpleMemoryState:
        """Initialize empty memory state."""
        return SimpleMemoryState(
            storage=torch.zeros(
                batch_size, self.config.memory_capacity, self.config.memory_dim, device=device
            ),
            importance=torch.zeros(batch_size, self.config.memory_capacity, device=device),
            usage_count=torch.zeros(batch_size, dtype=torch.long, device=device),
            current_position=torch.zeros(batch_size, dtype=torch.long, device=device),
        )

    def compute_surprise(
        self, input_sequence: torch.Tensor, content_type: Optional[str] = None
    ) -> torch.Tensor:
        """
        Compute unified surprise scores.

        Args:
            input_sequence: [batch, seq_len, model_dim]
            content_type: Optional content type for threshold adjustment

        Returns:
            surprise_scores: [batch, seq_len]
        """
        # Get raw surprise scores
        surprise = self.surprise_net(input_sequence).squeeze(-1)

        # Update running statistics if adaptation enabled
        if self.training and self.surprise_config.enable_adaptation:
            with torch.no_grad():
                current_mean = surprise.mean()
                current_std = surprise.std()

                alpha = self.surprise_config.adaptation_rate
                self.running_surprise_mean = (
                    1 - alpha
                ) * self.running_surprise_mean + alpha * current_mean
                self.running_surprise_std = (
                    1 - alpha
                ) * self.running_surprise_std + alpha * current_std

        return surprise

    def should_store(self, surprise: torch.Tensor, content_type: str = "default") -> torch.Tensor:
        """Determine if content should be stored based on surprise."""
        threshold = self.surprise_config.get_effective_threshold(content_type)

        # Apply adaptive threshold if enabled
        if self.surprise_config.enable_adaptation and hasattr(self, "running_surprise_mean"):
            # Adjust threshold based on running statistics
            # If mean surprise is high, increase threshold
            threshold = threshold * (1 + (self.running_surprise_mean - 0.5) * 0.5)

        return surprise > threshold

    def update_memory(
        self,
        input_sequence: torch.Tensor,
        memory_state: SimpleMemoryState,
        content_type: str = "default",
    ) -> SimpleMemoryState:
        """
        Update memory with simplified policy.

        Args:
            input_sequence: [batch, seq_len, model_dim]
            memory_state: Current memory state
            content_type: Type of content for policy adjustment

        Returns:
            Updated memory state
        """
        batch_size, seq_len, _ = input_sequence.shape

        # Compute surprise scores
        surprise = self.compute_surprise(input_sequence, content_type)

        # Encode input
        memory_input = self.memory_encoder(self.query_projection(input_sequence))

        # Process each sequence position
        for t in range(seq_len):
            store_mask = self.should_store(surprise[:, t], content_type)

            for b in range(batch_size):
                if not store_mask[b]:
                    continue

                # Get position to write
                if memory_state.usage_count[b] < self.config.memory_capacity:
                    # Have space - write to next position
                    pos = memory_state.current_position[b].item()
                else:
                    # Memory full - replace least important
                    pos = memory_state.importance[b].argmin().item()

                # Apply decay to all memories based on their importance
                if self.config.surprise_config.memory_priority != "recency":
                    for i in range(memory_state.usage_count[b].item()):
                        decay_rate = self.surprise_config.get_effective_decay(
                            memory_state.importance[b, i].item(), content_type
                        )
                        memory_state.importance[b, i] *= decay_rate

                # Store new memory
                memory_state.storage[b, pos] = memory_input[b, t]
                memory_state.importance[b, pos] = surprise[b, t]

                # Update counters
                if memory_state.usage_count[b] < self.config.memory_capacity:
                    memory_state.usage_count[b] += 1
                    memory_state.current_position[b] = (
                        memory_state.current_position[b] + 1
                    ) % self.config.memory_capacity

        return memory_state

    def retrieve_memory(
        self, query: torch.Tensor, memory_state: SimpleMemoryState, num_retrieve: int = 32
    ) -> torch.Tensor:
        """
        Retrieve relevant memories using simplified attention.

        Args:
            query: [batch, seq_len, model_dim]
            memory_state: Current memory state
            num_retrieve: Number of memories to retrieve

        Returns:
            retrieved: [batch, seq_len, memory_dim]
        """
        batch_size, seq_len, _ = query.shape
        device = query.device

        # Project query
        query_proj = self.query_projection(query)  # [batch, seq_len, memory_dim]

        retrieved_list = []
        for b in range(batch_size):
            if memory_state.usage_count[b] == 0:
                # No memories yet
                retrieved_list.append(torch.zeros(seq_len, self.config.memory_dim, device=device))
                continue

            # Get active memories
            num_memories = memory_state.usage_count[b].item()
            active_memories = memory_state.storage[b, :num_memories]  # [num_mem, memory_dim]
            active_importance = memory_state.importance[b, :num_memories]  # [num_mem]

            # Compute attention scores
            scores = torch.matmul(query_proj[b], active_memories.T) / math.sqrt(
                self.config.memory_dim
            )

            # Weight by importance if using balanced priority
            if self.config.surprise_config.memory_priority == "balanced":
                scores = scores + torch.log(active_importance + 1e-8)

            # Get top-k if we have more memories than needed
            if num_memories > num_retrieve:
                topk_scores, topk_indices = scores.topk(num_retrieve, dim=-1)
                attn_weights = F.softmax(topk_scores, dim=-1)

                # Gather top-k memories
                retrieved = torch.zeros(seq_len, self.config.memory_dim, device=device)
                for s in range(seq_len):
                    retrieved[s] = (
                        active_memories[topk_indices[s]] * attn_weights[s].unsqueeze(-1)
                    ).sum(dim=0)
            else:
                # Use all memories
                attn_weights = F.softmax(scores, dim=-1)
                retrieved = torch.matmul(attn_weights, active_memories)

            retrieved_list.append(retrieved)

        return torch.stack(retrieved_list, dim=0)

    def integrate_with_attention(
        self, attention_output: torch.Tensor, memory_output: torch.Tensor
    ) -> torch.Tensor:
        """
        Integrate memory with attention output using configured method.

        Args:
            attention_output: [batch, seq_len, model_dim]
            memory_output: [batch, seq_len, memory_dim]

        Returns:
            integrated: [batch, seq_len, model_dim]
        """
        if self.config.memory_integration == "gate":
            # Gated integration
            gate_input = torch.cat([attention_output, memory_output], dim=-1)
            gate = self.integration_gate(gate_input)

            # Project memory if needed
            if memory_output.shape[-1] != attention_output.shape[-1]:
                memory_proj = self.memory_projection(memory_output)
            else:
                memory_proj = memory_output

            return gate * attention_output + (1 - gate) * memory_proj

        elif self.config.memory_integration == "add":
            # Additive integration
            memory_proj = self.memory_projection(memory_output)
            return attention_output + memory_proj

        elif self.config.memory_integration == "concat":
            # Concatenation (requires projection elsewhere)
            return torch.cat([attention_output, memory_output], dim=-1)

        else:
            raise ValueError(f"Unknown integration method: {self.config.memory_integration}")

    def get_memory_stats(self, memory_state: SimpleMemoryState) -> dict:
        """Get simple memory statistics."""
        return {
            "usage_ratio": memory_state.usage_count.float() / self.config.memory_capacity,
            "avg_importance": memory_state.importance.sum(dim=1)
            / (memory_state.usage_count + 1e-8),
            "max_importance": memory_state.importance.max(dim=1).values,
        }


if __name__ == "__main__":
    # Test simplified memory
    config = SimplifiedMnemosyneConfig.small()
    memory = SimplifiedMemoryModule(config)

    # Test with dummy data
    batch_size = 2
    seq_len = 100
    device = DeviceManager.get_device()

    input_seq = torch.randn(batch_size, seq_len, config.model_dim, device=device)
    memory_state = memory.initialize_memory(batch_size, device)

    # Update memory
    memory_state = memory.update_memory(input_seq, memory_state, content_type="code")
    print(f"Memory usage: {memory_state.usage_count.tolist()}")

    # Retrieve memory
    query = torch.randn(batch_size, 50, config.model_dim, device=device)
    retrieved = memory.retrieve_memory(query, memory_state)
    print(f"Retrieved shape: {retrieved.shape}")

    # Test integration
    attention_out = torch.randn(batch_size, 50, config.model_dim, device=device)
    integrated = memory.integrate_with_attention(attention_out, retrieved)
    print(f"Integrated shape: {integrated.shape}")

    # Check stats
    stats = memory.get_memory_stats(memory_state)
    print(f"Memory stats: {stats}")
