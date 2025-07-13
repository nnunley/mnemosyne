"""
Titans Memory Module Implementation

This module implements the neural long-term memory system that learns at test time,
as described in the Titans paper. The memory can store information based on surprise
scores and retrieve relevant context for generation.
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config.mnemosyne_config import MnemosyneConfig


@dataclass
class MemoryState:
    """Container for memory state during inference."""

    storage: torch.Tensor  # [capacity, memory_dim]
    usage_counter: torch.Tensor  # [1] - tracks how much memory is used
    write_position: torch.Tensor  # [1] - current write position
    importance_scores: torch.Tensor  # [capacity] - importance of each memory slot
    timestamps: torch.Tensor  # [capacity] - when each slot was written

    def to(self, device):
        """Move all tensors to device."""
        return MemoryState(
            storage=self.storage.to(device),
            usage_counter=self.usage_counter.to(device),
            write_position=self.write_position.to(device),
            importance_scores=self.importance_scores.to(device),
            timestamps=self.timestamps.to(device),
        )


class NeuralMemoryModule(nn.Module):
    """
    Implements Mnemosyne-style neural memory with test-time learning.

    Key features:
    - Learns to memorize during inference via gradient updates
    - Surprise-based storage prioritization
    - Adaptive decay mechanism
    - Efficient retrieval via attention
    """

    def __init__(self, config: MnemosyneConfig):
        super().__init__()
        self.config = config

        # Memory network (learns to store information)
        self.memory_encoder = self._build_memory_network()
        self.memory_decoder = self._build_memory_network()

        # Surprise computation network
        self.surprise_net = nn.Sequential(
            nn.Linear(config.model_dim, config.memory_dim),
            nn.ReLU(),
            nn.Dropout(config.memory_dropout),
            nn.Linear(config.memory_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

        # Memory query network (for retrieval)
        self.query_net = nn.Linear(config.model_dim, config.memory_dim)
        self.key_net = nn.Linear(config.memory_dim, config.memory_dim)
        self.value_net = nn.Linear(config.memory_dim, config.memory_dim)

        # Memory update network
        self.update_gate = nn.Sequential(
            nn.Linear(config.memory_dim * 2, config.memory_dim),
            nn.ReLU(),
            nn.Linear(config.memory_dim, config.memory_dim),
            nn.Sigmoid(),
        )

        # Decay computation
        self.decay_net = nn.Sequential(
            nn.Linear(3, 64),  # [surprise, usage_ratio, time_delta]
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        # Layer normalization
        self.layer_norm = nn.LayerNorm(config.memory_dim)

        # Initialize parameters
        self._init_weights()

    def _build_memory_network(self) -> nn.Module:
        """Build the deep memory network."""
        layers = []
        dim = self.config.memory_dim

        for i in range(self.config.memory_num_layers):
            layers.extend(
                [
                    nn.Linear(dim, dim),
                    nn.LayerNorm(dim),
                    nn.ReLU(),
                    nn.Dropout(self.config.memory_dropout),
                ]
            )

        return nn.Sequential(*layers)

    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def initialize_memory_state(
        self, batch_size: int = 1, device: torch.device = None
    ) -> MemoryState:
        """Initialize empty memory state."""
        if device is None:
            device = next(self.parameters()).device

        return MemoryState(
            storage=torch.zeros(
                batch_size, self.config.memory_capacity, self.config.memory_dim, device=device
            ),
            usage_counter=torch.zeros(batch_size, 1, device=device),
            write_position=torch.zeros(batch_size, 1, dtype=torch.long, device=device),
            importance_scores=torch.zeros(batch_size, self.config.memory_capacity, device=device),
            timestamps=torch.zeros(batch_size, self.config.memory_capacity, device=device),
        )

    def compute_surprise(
        self, input_sequence: torch.Tensor, memory_state: MemoryState
    ) -> torch.Tensor:
        """
        Compute surprise score for input sequence.

        Args:
            input_sequence: [batch, seq_len, model_dim]
            memory_state: Current memory state

        Returns:
            surprise_scores: [batch, seq_len]
        """
        batch_size, seq_len, _ = input_sequence.shape

        # Method 1: Direct surprise network
        surprise_direct = self.surprise_net(input_sequence).squeeze(-1)

        # Method 2: Reconstruction-based surprise
        if self.config.surprise_computation_method in ["reconstruction_error", "both"]:
            # Try to reconstruct input from memory
            reconstruction = self.reconstruct_from_memory(memory_state, input_sequence)
            reconstruction_error = F.mse_loss(
                reconstruction, input_sequence, reduction="none"
            ).mean(dim=-1)

            # Normalize to [0, 1]
            reconstruction_surprise = torch.sigmoid(reconstruction_error)

            if self.config.surprise_computation_method == "both":
                # Combine both methods
                surprise_scores = 0.5 * surprise_direct + 0.5 * reconstruction_surprise
            else:
                surprise_scores = reconstruction_surprise
        else:
            surprise_scores = surprise_direct

        # Apply smoothing if configured
        if self.config.surprise_smoothing_factor > 0:
            # Exponential moving average across sequence
            smoothed = torch.zeros_like(surprise_scores)
            smoothed[:, 0] = surprise_scores[:, 0]

            for t in range(1, seq_len):
                alpha = self.config.surprise_smoothing_factor
                smoothed[:, t] = alpha * surprise_scores[:, t] + (1 - alpha) * smoothed[:, t - 1]

            surprise_scores = smoothed

        return surprise_scores

    def update_memory(
        self,
        input_sequence: torch.Tensor,
        memory_state: MemoryState,
        surprise_scores: Optional[torch.Tensor] = None,
        current_timestep: int = 0,
    ) -> Tuple[MemoryState, torch.Tensor]:
        """
        Update memory based on input and surprise scores.

        This is where the "learning at test time" happens through gradient updates.
        """
        batch_size, seq_len, model_dim = input_sequence.shape

        # Compute surprise if not provided
        if surprise_scores is None:
            surprise_scores = self.compute_surprise(input_sequence, memory_state)

        # Encode input into memory space
        memory_input = self.memory_encoder(input_sequence)

        # Process each position in the sequence to decide what to remember
        for t in range(seq_len):
            surprise = surprise_scores[:, t]

            # Decide if we should store this token based on surprise threshold
            # High surprise = unexpected/important information worth remembering
            should_store = surprise > self.config.surprise_threshold_low

            for b in range(batch_size):
                if should_store[b]:
                    # Get current write position in circular buffer
                    write_pos = memory_state.write_position[b].item()

                    # Compute adaptive decay rate based on:
                    # - Current surprise (higher surprise = less decay for existing memories)
                    # - Memory fullness (fuller memory = more aggressive decay)
                    # - Time (older memories decay more)
                    decay_rate = self._compute_adaptive_decay(
                        surprise[b],
                        memory_state.usage_counter[b] / self.config.memory_capacity,
                        current_timestep,
                    )

                    # Apply decay to all existing memories
                    # This implements forgetting - less important memories fade over time
                    memory_state.storage[b] *= decay_rate
                    memory_state.importance_scores[b] *= decay_rate

                    # Store new memory
                    if write_pos < self.config.memory_capacity:
                        # Memory has space - write to next position
                        memory_state.storage[b, write_pos] = memory_input[b, t]
                        memory_state.importance_scores[b, write_pos] = surprise[b]
                        memory_state.timestamps[b, write_pos] = current_timestep + t

                        # Update write position and usage counter
                        memory_state.write_position[b] += 1
                        memory_state.usage_counter[b] = min(
                            memory_state.usage_counter[b] + 1, self.config.memory_capacity
                        )
                    else:
                        # Memory is full - need to replace least important memory
                        # This ensures we keep the most valuable information
                        min_importance_idx = memory_state.importance_scores[b].argmin()

                        # Only replace if new memory is more important
                        if surprise[b] > memory_state.importance_scores[b, min_importance_idx]:
                            memory_state.storage[b, min_importance_idx] = memory_input[b, t]
                            memory_state.importance_scores[b, min_importance_idx] = surprise[b]
                            memory_state.timestamps[b, min_importance_idx] = current_timestep + t

        return memory_state, surprise_scores

    def _compute_adaptive_decay(
        self, surprise: torch.Tensor, usage_ratio: torch.Tensor, timestep: int
    ) -> torch.Tensor:
        """Compute adaptive decay rate based on surprise and memory usage."""
        if not self.config.memory_decay_adaptive:
            return self.config.memory_decay_base

        # Create input for decay network
        decay_input = torch.stack(
            [
                surprise,
                usage_ratio,
                torch.tensor(timestep / 10000.0, device=surprise.device),  # Normalize timestep
            ]
        )

        # Compute decay through network
        decay_modifier = self.decay_net(decay_input).squeeze()

        # Apply to base decay
        return self.config.memory_decay_base * (0.5 + decay_modifier)

    def query_memory(
        self, query: torch.Tensor, memory_state: MemoryState, num_retrieved: int = 32
    ) -> torch.Tensor:
        """
        Retrieve relevant memories using attention mechanism.

        Args:
            query: [batch, seq_len, model_dim]
            memory_state: Current memory state
            num_retrieved: Number of memories to retrieve

        Returns:
            retrieved_memory: [batch, seq_len, memory_dim]
        """
        batch_size, seq_len, _ = query.shape

        # Project query
        Q = self.query_net(query)  # [batch, seq_len, memory_dim]

        # Get keys and values from memory
        # Only use filled memory slots (usage_counter tracks how many memories are stored)
        num_memories = memory_state.usage_counter.long().squeeze()

        retrieved_memories = []

        for b in range(batch_size):
            if num_memories[b] > 0:
                # Get active memories from storage
                # memory_state.storage shape: [batch, memory_capacity, memory_dim]
                # We slice to get only the filled slots: [num_mem, memory_dim]
                active_memories = memory_state.storage[
                    b, : num_memories[b]
                ]  # [num_mem, memory_dim]

                # Transform memories into key and value representations
                # This allows the model to learn what aspects of memories to match (K)
                # and what information to retrieve (V)
                K = self.key_net(active_memories)  # [num_mem, memory_dim]
                V = self.value_net(active_memories)  # [num_mem, memory_dim]

                # Compute attention scores between queries and memory keys
                # Q[b] shape: [seq_len, memory_dim], K shape: [num_mem, memory_dim]
                # Result: [seq_len, num_mem] - each query position attends to all memories
                scores = torch.matmul(Q[b], K.T) / math.sqrt(
                    self.config.memory_dim
                )  # [seq_len, num_mem]

                # Weight by importance scores (learned relevance of each memory)
                # Adding log(importance) acts as a multiplicative factor in softmax
                # This helps the model focus on more important memories
                importance = memory_state.importance_scores[b, : num_memories[b]]
                scores = scores + torch.log(importance + 1e-8)

                # Retrieve top-k most relevant memories for efficiency
                if num_memories[b] > num_retrieved:
                    # Select top-k memories for each sequence position
                    # topk_scores: [seq_len, num_retrieved] - highest attention scores
                    # topk_indices: [seq_len, num_retrieved] - indices of selected memories
                    topk_scores, topk_indices = scores.topk(num_retrieved, dim=-1)
                    attn_weights = F.softmax(topk_scores, dim=-1)

                    # Gather the value vectors for selected memories
                    # For each sequence position, we need to index into V using topk_indices
                    retrieved = torch.zeros(
                        seq_len, num_retrieved, self.config.memory_dim, device=query.device
                    )
                    for s in range(seq_len):
                        # V[topk_indices[s]] selects the top-k value vectors for position s
                        retrieved[s] = V[topk_indices[s]]

                    # Weighted sum of retrieved memories
                    # attn_weights: [seq_len, num_retrieved] -> [seq_len, num_retrieved, 1]
                    # retrieved: [seq_len, num_retrieved, memory_dim]
                    # Result: [seq_len, memory_dim]
                    memory_out = torch.sum(retrieved * attn_weights.unsqueeze(-1), dim=1)
                else:
                    # If we have fewer memories than num_retrieved, use all of them
                    attn_weights = F.softmax(scores, dim=-1)
                    memory_out = torch.matmul(attn_weights, V)
            else:
                # No memories yet - return zeros
                # This handles the case at the beginning when memory is empty
                memory_out = torch.zeros(seq_len, self.config.memory_dim, device=query.device)

            retrieved_memories.append(memory_out)

        # Stack batch
        retrieved_memory = torch.stack(retrieved_memories, dim=0)

        # Layer norm
        retrieved_memory = self.layer_norm(retrieved_memory)

        return retrieved_memory

    def reconstruct_from_memory(
        self, memory_state: MemoryState, target_shape: torch.Tensor
    ) -> torch.Tensor:
        """
        Attempt to reconstruct input from memory for surprise computation.
        """
        batch_size, seq_len, model_dim = target_shape.shape

        # Create a dummy query
        dummy_query = torch.randn(batch_size, seq_len, model_dim, device=target_shape.device)

        # Retrieve memories
        retrieved = self.query_memory(dummy_query, memory_state)

        # Decode to input space
        # Note: This is simplified - in practice you'd need a proper decoder
        reconstruction = self.memory_decoder(retrieved)

        # Project to model dimension if needed
        if reconstruction.shape[-1] != model_dim:
            projection = nn.Linear(self.config.memory_dim, model_dim, device=target_shape.device)
            reconstruction = projection(reconstruction)

        return reconstruction

    def get_memory_stats(self, memory_state: MemoryState) -> Dict[str, torch.Tensor]:
        """Get statistics about current memory state."""
        return {
            "usage_ratio": memory_state.usage_counter / self.config.memory_capacity,
            "avg_importance": memory_state.importance_scores.mean(dim=-1),
            "max_importance": memory_state.importance_scores.max(dim=-1).values,
            "min_importance": memory_state.importance_scores.min(dim=-1).values,
            "newest_timestamp": memory_state.timestamps.max(dim=-1).values,
            "oldest_timestamp": memory_state.timestamps[memory_state.timestamps > 0]
            .min(dim=-1)
            .values
            if (memory_state.timestamps > 0).any()
            else torch.zeros_like(memory_state.usage_counter),
        }

    def compress_memory(self, memory_state: MemoryState) -> MemoryState:
        """
        Compress memory when approaching capacity limits.
        This is called periodically during long generation.
        """
        batch_size = memory_state.storage.shape[0]

        for b in range(batch_size):
            usage = memory_state.usage_counter[b].item()

            if usage > 0.9 * self.config.memory_capacity:
                # Sort by importance
                importance_sorted, indices = memory_state.importance_scores[b].sort(descending=True)

                # Keep top 80% most important
                keep_ratio = 0.8
                num_keep = int(usage * keep_ratio)

                # Create new compressed state
                new_storage = torch.zeros_like(memory_state.storage[b])
                new_importance = torch.zeros_like(memory_state.importance_scores[b])
                new_timestamps = torch.zeros_like(memory_state.timestamps[b])

                # Copy important memories
                keep_indices = indices[:num_keep]
                new_storage[:num_keep] = memory_state.storage[b][keep_indices]
                new_importance[:num_keep] = memory_state.importance_scores[b][keep_indices]
                new_timestamps[:num_keep] = memory_state.timestamps[b][keep_indices]

                # Update state
                memory_state.storage[b] = new_storage
                memory_state.importance_scores[b] = new_importance
                memory_state.timestamps[b] = new_timestamps
                memory_state.usage_counter[b] = num_keep
                memory_state.write_position[b] = num_keep

        return memory_state


class MemoryIntegrationStrategy(nn.Module):
    """
    Implements different strategies for integrating memory with attention.
    Supports MAC (Memory as Context), MAL (Memory as Layer), and MAG (Memory as Gate).
    """

    def __init__(self, strategy: str, model_dim: int, memory_dim: int, dropout: float = 0.1):
        super().__init__()
        self.strategy = strategy
        self.model_dim = model_dim
        self.memory_dim = memory_dim

        if strategy == "MAG":
            # Memory as Gate
            self.gate = nn.Sequential(
                nn.Linear(model_dim + memory_dim, model_dim),
                nn.LayerNorm(model_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(model_dim, model_dim),
                nn.Sigmoid(),
            )

        elif strategy == "MAL":
            # Memory as Layer
            self.memory_layer = nn.Sequential(
                nn.Linear(memory_dim, model_dim),
                nn.LayerNorm(model_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.fusion = nn.Linear(model_dim * 2, model_dim)

        elif strategy == "MAC":
            # Memory as Context - just concatenation
            self.projection = nn.Linear(memory_dim, model_dim)

        else:
            raise ValueError(f"Unknown integration strategy: {strategy}")

    def forward(self, attention_output: torch.Tensor, memory_output: torch.Tensor) -> torch.Tensor:
        """
        Integrate memory with attention output.

        Args:
            attention_output: [batch, seq_len, model_dim]
            memory_output: [batch, seq_len, memory_dim]

        Returns:
            integrated: [batch, seq_len, model_dim]
        """
        if self.strategy == "MAG":
            # Project memory to model dimension
            if memory_output.shape[-1] != self.model_dim:
                memory_proj = nn.Linear(
                    self.memory_dim, self.model_dim, device=memory_output.device
                )(memory_output)
            else:
                memory_proj = memory_output

            # Compute gate
            gate_input = torch.cat([attention_output, memory_output], dim=-1)
            gate = self.gate(gate_input)

            # Apply gate
            integrated = gate * attention_output + (1 - gate) * memory_proj

        elif self.strategy == "MAL":
            # Transform memory
            memory_transformed = self.memory_layer(memory_output)

            # Fuse with attention
            fused = torch.cat([attention_output, memory_transformed], dim=-1)
            integrated = self.fusion(fused)

        elif self.strategy == "MAC":
            # Project and add to context
            memory_proj = self.projection(memory_output)
            integrated = attention_output + memory_proj

        return integrated


if __name__ == "__main__":
    # Test the memory module
    from ..config.mnemosyne_config import MnemosyneConfig

    config = MnemosyneConfig(model_dim=768, memory_dim=512, memory_capacity=10000, memory_num_layers=4)

    # Create memory module
    memory_module = NeuralMemoryModule(config)

    # Initialize memory state
    memory_state = memory_module.initialize_memory_state(batch_size=2)

    # Test input
    batch_size = 2
    seq_len = 100
    input_seq = torch.randn(batch_size, seq_len, config.model_dim)

    # Compute surprise
    surprise_scores = memory_module.compute_surprise(input_seq, memory_state)
    print(f"Surprise scores shape: {surprise_scores.shape}")
    print(f"Mean surprise: {surprise_scores.mean():.3f}")

    # Update memory
    memory_state, _ = memory_module.update_memory(input_seq, memory_state)
    print(f"Memory usage: {memory_state.usage_counter}")

    # Query memory
    query = torch.randn(batch_size, 50, config.model_dim)
    retrieved = memory_module.query_memory(query, memory_state)
    print(f"Retrieved memory shape: {retrieved.shape}")

    # Test integration
    integration = MemoryIntegrationStrategy("MAG", config.model_dim, config.memory_dim)
    attention_out = torch.randn(batch_size, 50, config.model_dim)
    integrated = integration(attention_out, retrieved)
    print(f"Integrated output shape: {integrated.shape}")
