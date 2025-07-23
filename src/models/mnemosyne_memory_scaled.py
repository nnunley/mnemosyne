"""
Scaled Mnemosyne Memory for 1M+ Token Context Windows

Implements optimizations for handling massive memory banks:
- Hierarchical memory structure (coarse -> fine retrieval)
- Advanced compression techniques (quantization + PCA)
- Efficient indexing with FAISS-like approximation
- Smart consolidation strategies for large-scale memory

Based on Titans paper: "Learning to Memorize at Test Time"
Target: 1-2M token context with <4GB memory usage
"""

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mnemosyne_memory_integrated import IntegratedTitansConfig


@dataclass
class ScaledMnemosyneConfig:
    """Configuration for scaled Mnemosyne memory supporting 1M+ tokens."""

    # Memory capacity (target: 1-2M tokens)
    memory_capacity: int = 1500000  # 1.5M capacity
    memory_dim: int = 768
    memory_heads: int = 8

    # Hierarchical memory structure
    use_hierarchical_memory: bool = True
    coarse_memory_capacity: int = 50000  # Coarse index (50K)
    fine_memory_capacity: int = 1450000  # Fine storage (1.45M)
    cluster_size: int = 29  # ~50K clusters of 29 items each

    # Advanced compression
    use_advanced_compression: bool = True
    quantization_bits: int = 8  # 8-bit quantization
    pca_components: int = 256  # PCA from 768 -> 256
    use_product_quantization: bool = True
    pq_subvectors: int = 8  # Product quantization

    # Efficient retrieval
    coarse_retrieval_k: int = 100  # Initial coarse retrieval
    fine_retrieval_k: int = 20  # Final fine retrieval
    use_approximate_search: bool = True

    # Smart consolidation
    consolidation_strategy: str = "hierarchical"  # hierarchical, clustering, lru
    consolidation_batch_size: int = 10000
    importance_decay_rate: float = 0.995

    # Memory management thresholds
    memory_threshold: float = 0.3  # Lower threshold for more storage
    surprise_history_length: int = 1000
    adaptive_threshold: bool = True

    # Performance optimizations
    use_memory_mapping: bool = False  # For very large memories
    batch_memory_updates: bool = True
    update_batch_size: int = 1000

    # Test-time learning
    enable_test_time_learning: bool = True
    test_time_lr: float = 0.005
    memory_momentum: float = 0.9


class AdvancedMemoryCompressor(nn.Module):
    """
    Advanced compression for massive memory banks.
    Combines PCA, quantization, and product quantization.
    """

    def __init__(self, config: ScaledMnemosyneConfig):
        super().__init__()
        self.config = config

        # PCA compression
        if config.use_advanced_compression and config.pca_components < config.memory_dim:
            self.pca_projection = nn.Linear(config.memory_dim, config.pca_components, bias=False)
            self.pca_reconstruction = nn.Linear(
                config.pca_components, config.memory_dim, bias=False
            )
            self.compressed_dim = config.pca_components
        else:
            self.pca_projection = nn.Identity()
            self.pca_reconstruction = nn.Identity()
            self.compressed_dim = config.memory_dim

        # Quantization parameters
        if config.quantization_bits < 32:
            self.register_buffer("quantization_scale", torch.tensor(1.0))
            self.register_buffer("quantization_zero_point", torch.tensor(0.0))
            self.quantization_levels = 2**config.quantization_bits - 1

        # Product quantization setup
        if config.use_product_quantization:
            self.pq_subvector_dim = self.compressed_dim // config.pq_subvectors
            self.pq_codebooks = nn.Parameter(
                torch.randn(config.pq_subvectors, 256, self.pq_subvector_dim)
            )  # 256 codes per subvector

    def compress(self, memory_vectors: torch.Tensor) -> torch.Tensor:
        """Compress memory vectors for storage."""
        # PCA compression
        compressed = self.pca_projection(memory_vectors)

        if self.config.use_product_quantization:
            # Product quantization
            batch_size = compressed.shape[0]
            compressed_pq = compressed.view(batch_size, self.config.pq_subvectors, -1)

            # Find nearest codes for each subvector
            pq_codes = []
            for i in range(self.config.pq_subvectors):
                subvectors = compressed_pq[:, i]  # [batch, subvector_dim]
                codebook = self.pq_codebooks[i]  # [256, subvector_dim]

                # Compute distances
                distances = torch.cdist(subvectors, codebook)
                codes = distances.argmin(dim=1)
                pq_codes.append(codes)

            return torch.stack(pq_codes, dim=1)  # [batch, pq_subvectors]

        elif self.config.quantization_bits < 32:
            # Scalar quantization
            quantized = torch.quantize_per_tensor(
                compressed,
                self.quantization_scale,
                self.quantization_zero_point.long(),
                torch.quint8 if self.config.quantization_bits == 8 else torch.qint8,
            )
            return quantized

        return compressed

    def decompress(self, compressed_vectors: torch.Tensor) -> torch.Tensor:
        """Decompress memory vectors for use."""
        if self.config.use_product_quantization:
            # Reconstruct from PQ codes
            batch_size, num_subvectors = compressed_vectors.shape
            reconstructed_subvectors = []

            for i in range(num_subvectors):
                codes = compressed_vectors[:, i]
                subvectors = self.pq_codebooks[i][codes]  # [batch, subvector_dim]
                reconstructed_subvectors.append(subvectors)

            reconstructed = torch.cat(reconstructed_subvectors, dim=1)

        elif hasattr(self, "quantization_scale"):
            # Dequantize
            reconstructed = compressed_vectors.dequantize()

        else:
            reconstructed = compressed_vectors

        # PCA reconstruction
        return self.pca_reconstruction(reconstructed)


class HierarchicalMemoryIndex(nn.Module):
    """
    Hierarchical indexing for fast retrieval from massive memory banks.
    Uses coarse-to-fine search similar to FAISS IVF.
    """

    def __init__(self, config: ScaledMnemosyneConfig):
        super().__init__()
        self.config = config

        # Coarse centroids for initial clustering
        self.register_buffer(
            "coarse_centroids", torch.zeros(config.coarse_memory_capacity, config.memory_dim)
        )

        # Cluster assignments for fine memories
        self.register_buffer(
            "cluster_assignments", torch.full((config.fine_memory_capacity,), -1, dtype=torch.long)
        )

        # Memory for fast centroid updates
        self.register_buffer("centroid_counts", torch.zeros(config.coarse_memory_capacity))

        self.num_coarse_centroids = 0
        self.num_fine_memories = 0

    def add_coarse_centroid(self, centroid: torch.Tensor) -> int:
        """Add a coarse centroid and return its index."""
        if self.num_coarse_centroids < self.config.coarse_memory_capacity:
            idx = self.num_coarse_centroids
            self.coarse_centroids[idx] = centroid
            self.num_coarse_centroids += 1
            return idx
        else:
            # Find least used centroid
            idx = self.centroid_counts.argmin().item()
            self.coarse_centroids[idx] = centroid
            self.centroid_counts[idx] = 0
            return idx

    def assign_to_cluster(self, memory_vector: torch.Tensor, memory_idx: int) -> int:
        """Assign a memory to the best cluster."""
        if self.num_coarse_centroids == 0:
            # First memory - create first centroid
            centroid_idx = self.add_coarse_centroid(memory_vector)
            self.cluster_assignments[memory_idx] = centroid_idx
            return centroid_idx

        # Find best centroid
        distances = torch.norm(
            self.coarse_centroids[: self.num_coarse_centroids] - memory_vector, dim=1
        )
        best_centroid = distances.argmin().item()

        # Update centroid (moving average)
        alpha = 1.0 / (self.centroid_counts[best_centroid] + 1)
        self.coarse_centroids[best_centroid] = (1 - alpha) * self.coarse_centroids[
            best_centroid
        ] + alpha * memory_vector
        self.centroid_counts[best_centroid] += 1

        self.cluster_assignments[memory_idx] = best_centroid
        return best_centroid

    def coarse_search(self, query: torch.Tensor, k: int) -> torch.Tensor:
        """Find k nearest coarse centroids."""
        if self.num_coarse_centroids == 0:
            return torch.empty(0, dtype=torch.long, device=query.device)

        distances = torch.norm(
            self.coarse_centroids[: self.num_coarse_centroids] - query.unsqueeze(0), dim=1
        )

        k = min(k, self.num_coarse_centroids)
        _, indices = torch.topk(distances, k, largest=False)
        return indices


class ScaledMemoryBank(nn.Module):
    """
    Scaled memory bank supporting 1M+ tokens with efficient storage and retrieval.
    """

    def __init__(self, config: ScaledMnemosyneConfig):
        super().__init__()
        self.config = config

        # Memory storage (compressed)
        self.compressor = AdvancedMemoryCompressor(config)
        self.hierarchical_index = HierarchicalMemoryIndex(config)

        # Determine compressed storage size
        if config.use_product_quantization:
            storage_dim = config.pq_subvectors  # Store PQ codes
        elif config.use_advanced_compression:
            storage_dim = config.pca_components
        else:
            storage_dim = config.memory_dim

        # Compressed memory storage
        if config.use_product_quantization:
            self.register_buffer(
                "compressed_memory_keys",
                torch.zeros(config.memory_capacity, config.pq_subvectors, dtype=torch.long),
            )
            self.register_buffer(
                "compressed_memory_values",
                torch.zeros(config.memory_capacity, config.pq_subvectors, dtype=torch.long),
            )
        else:
            self.register_buffer(
                "compressed_memory_keys", torch.zeros(config.memory_capacity, storage_dim)
            )
            self.register_buffer(
                "compressed_memory_values", torch.zeros(config.memory_capacity, storage_dim)
            )

        # Metadata
        self.register_buffer(
            "memory_timestamps", torch.zeros(config.memory_capacity, dtype=torch.long)
        )
        self.register_buffer("memory_importance", torch.zeros(config.memory_capacity))
        self.register_buffer(
            "memory_cluster_ids", torch.full((config.memory_capacity,), -1, dtype=torch.long)
        )

        # Memory management
        self.register_buffer("current_timestep", torch.tensor(0, dtype=torch.long))
        self.num_memories = 0

        # Surprise tracking for adaptive thresholding
        self.surprise_history = deque(maxlen=config.surprise_history_length)

        # Batch update buffer
        self.pending_updates = []

    def add_memory(self, key: torch.Tensor, value: torch.Tensor, importance: float = 1.0):
        """Add memory with efficient batched updates."""
        if self.config.batch_memory_updates:
            self.pending_updates.append((key, value, importance))
            if len(self.pending_updates) >= self.config.update_batch_size:
                self._flush_pending_updates()
        else:
            self._add_single_memory(key, value, importance)

    def _add_single_memory(self, key: torch.Tensor, value: torch.Tensor, importance: float):
        """Add a single memory to the bank."""
        # Compress key and value
        compressed_key = self.compressor.compress(key.unsqueeze(0)).squeeze(0)
        compressed_value = self.compressor.compress(value.unsqueeze(0)).squeeze(0)

        # Assign to cluster
        cluster_id = self.hierarchical_index.assign_to_cluster(key, self.num_memories)

        # Store in appropriate slot
        if self.num_memories < self.config.memory_capacity:
            idx = self.num_memories
            self.num_memories += 1
        else:
            # Need to evict - use smart consolidation
            idx = self._find_eviction_candidate()

        # Store compressed memory
        self.compressed_memory_keys[idx] = compressed_key
        self.compressed_memory_values[idx] = compressed_value
        self.memory_timestamps[idx] = self.current_timestep
        self.memory_importance[idx] = importance
        self.memory_cluster_ids[idx] = cluster_id

    def _flush_pending_updates(self):
        """Flush all pending memory updates as a batch."""
        if not self.pending_updates:
            return

        # Batch compress all updates
        keys = torch.stack([update[0] for update in self.pending_updates])
        values = torch.stack([update[1] for update in self.pending_updates])
        importances = [update[2] for update in self.pending_updates]

        compressed_keys = self.compressor.compress(keys)
        compressed_values = self.compressor.compress(values)

        # Add each memory
        for i, importance in enumerate(importances):
            self._store_compressed_memory(compressed_keys[i], compressed_values[i], importance)

        self.pending_updates.clear()

    def _store_compressed_memory(self, compressed_key, compressed_value, importance):
        """Store pre-compressed memory."""
        if self.num_memories < self.config.memory_capacity:
            idx = self.num_memories
            self.num_memories += 1
        else:
            idx = self._find_eviction_candidate()

        # Decompress key for clustering (only key needed)
        key_for_clustering = self.compressor.decompress(compressed_key.unsqueeze(0)).squeeze(0)
        cluster_id = self.hierarchical_index.assign_to_cluster(key_for_clustering, idx)

        self.compressed_memory_keys[idx] = compressed_key
        self.compressed_memory_values[idx] = compressed_value
        self.memory_timestamps[idx] = self.current_timestep
        self.memory_importance[idx] = importance
        self.memory_cluster_ids[idx] = cluster_id

    def query_memory(self, queries: torch.Tensor, k: int = 20) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Efficient hierarchical memory query.

        Args:
            queries: Query vectors [batch_size, seq_len, memory_dim]
            k: Number of memories to retrieve

        Returns:
            retrieved_values: Retrieved memory values
            attention_weights: Attention weights
        """
        if self.num_memories == 0:
            batch_size, seq_len = queries.shape[:2]
            return (
                torch.zeros(batch_size, seq_len, k, self.config.memory_dim, device=queries.device),
                torch.zeros(batch_size, seq_len, k, device=queries.device),
            )

        # Flush any pending updates
        if self.pending_updates:
            self._flush_pending_updates()

        batch_size, seq_len, _ = queries.shape
        device = queries.device

        all_retrieved_values = []
        all_attention_weights = []

        for b in range(batch_size):
            for s in range(seq_len):
                query = queries[b, s]  # [memory_dim]

                # Step 1: Coarse search
                coarse_candidates = self.hierarchical_index.coarse_search(
                    query, self.config.coarse_retrieval_k
                )

                if len(coarse_candidates) == 0:
                    # No memories yet
                    retrieved_values = torch.zeros(k, self.config.memory_dim, device=device)
                    attention_weights = torch.zeros(k, device=device)
                else:
                    # Step 2: Fine search within selected clusters
                    candidate_indices = []
                    for cluster_id in coarse_candidates:
                        cluster_mask = self.memory_cluster_ids[: self.num_memories] == cluster_id
                        cluster_indices = cluster_mask.nonzero(as_tuple=True)[0]
                        candidate_indices.extend(cluster_indices.tolist())

                    candidate_indices = list(set(candidate_indices))  # Remove duplicates
                    candidate_indices = candidate_indices[
                        : min(len(candidate_indices), k * 3)
                    ]  # Limit search

                    if not candidate_indices:
                        retrieved_values = torch.zeros(k, self.config.memory_dim, device=device)
                        attention_weights = torch.zeros(k, device=device)
                    else:
                        # Decompress candidate keys for scoring
                        candidate_compressed_keys = self.compressed_memory_keys[candidate_indices]
                        candidate_keys = self.compressor.decompress(candidate_compressed_keys)

                        # Compute similarity scores
                        scores = torch.matmul(query.unsqueeze(0), candidate_keys.T).squeeze(0)

                        # Apply temporal decay and importance weighting
                        candidate_timestamps = self.memory_timestamps[candidate_indices]
                        time_diff = self.current_timestep - candidate_timestamps
                        decay = self.config.importance_decay_rate ** time_diff.float()

                        candidate_importance = self.memory_importance[candidate_indices]
                        scores = scores * decay * candidate_importance

                        # Get top-k
                        k_actual = min(k, len(candidate_indices))
                        topk_scores, topk_rel_indices = torch.topk(scores, k_actual)
                        topk_indices = [candidate_indices[i] for i in topk_rel_indices.tolist()]

                        # Retrieve and decompress values
                        retrieved_compressed = self.compressed_memory_values[topk_indices]
                        retrieved_values = self.compressor.decompress(retrieved_compressed)

                        # Pad if necessary
                        if k_actual < k:
                            padding = torch.zeros(
                                k - k_actual, self.config.memory_dim, device=device
                            )
                            retrieved_values = torch.cat([retrieved_values, padding], dim=0)
                            topk_scores = F.pad(topk_scores, (0, k - k_actual))

                        # Compute attention weights
                        attention_weights = F.softmax(topk_scores, dim=0)

                all_retrieved_values.append(retrieved_values)
                all_attention_weights.append(attention_weights)

        # Reshape to expected output format
        retrieved_values_tensor = torch.stack(all_retrieved_values).view(batch_size, seq_len, k, -1)
        attention_weights_tensor = torch.stack(all_attention_weights).view(batch_size, seq_len, k)

        return retrieved_values_tensor, attention_weights_tensor

    def _find_eviction_candidate(self) -> int:
        """Find the best candidate for eviction using smart consolidation."""
        if self.config.consolidation_strategy == "lru":
            # Least recently used
            return self.memory_timestamps[: self.num_memories].argmin().item()

        elif self.config.consolidation_strategy == "importance":
            # Least important
            return self.memory_importance[: self.num_memories].argmin().item()

        else:  # hierarchical
            # Combined score considering recency and importance
            age_scores = (
                self.current_timestep - self.memory_timestamps[: self.num_memories]
            ).float()
            age_scores = age_scores / (age_scores.max() + 1e-8)  # Normalize
            importance_scores = self.memory_importance[: self.num_memories]
            importance_scores = importance_scores / (importance_scores.max() + 1e-8)

            combined_scores = importance_scores - 0.3 * age_scores  # Prefer recent & important
            return combined_scores.argmin().item()

    def get_adaptive_threshold(self) -> float:
        """Compute adaptive threshold based on surprise history."""
        if not self.config.adaptive_threshold or not self.surprise_history:
            return self.config.memory_threshold

        recent_surprises = list(self.surprise_history)[-100:]  # Last 100 surprises
        if len(recent_surprises) < 10:
            return self.config.memory_threshold

        # Use 75th percentile as threshold
        threshold = np.percentile(recent_surprises, 75)
        return max(0.1, min(0.9, threshold))  # Clamp between 0.1 and 0.9

    def update_surprise_history(self, surprise: float):
        """Update surprise history for adaptive thresholding."""
        self.surprise_history.append(surprise)

    def step(self):
        """Increment timestep."""
        self.current_timestep += 1

    def get_memory_stats(self) -> Dict[str, float]:
        """Get memory bank statistics."""
        return {
            "num_memories": self.num_memories,
            "capacity_usage": self.num_memories / self.config.memory_capacity,
            "num_clusters": self.hierarchical_index.num_coarse_centroids,
            "avg_cluster_size": self.num_memories
            / max(1, self.hierarchical_index.num_coarse_centroids),
            "current_threshold": self.get_adaptive_threshold(),
            "pending_updates": len(self.pending_updates),
        }


class ScaledMnemosyneMemoryLayer(nn.Module):
    """
    Scaled Mnemosyne memory layer supporting 1M+ token contexts.
    Drop-in replacement for standard memory layer.
    """

    def __init__(self, config: ScaledMnemosyneConfig):
        super().__init__()
        self.config = config

        # Scaled memory bank
        self.memory_bank = ScaledMemoryBank(config)

        # Memory integration layers
        self.memory_attention = nn.MultiheadAttention(
            embed_dim=config.memory_dim,
            num_heads=config.memory_heads,
            dropout=0.1,
            batch_first=True,
        )

        # Gating for memory integration
        self.memory_gate = nn.Sequential(
            nn.Linear(config.memory_dim * 2, config.memory_dim), nn.Sigmoid()
        )

        # Surprise computation
        self.surprise_projector = nn.Linear(config.memory_dim, 1)

        # Layer normalization
        self.layer_norm = nn.LayerNorm(config.memory_dim)

    def forward(
        self, hidden_states: torch.Tensor, training: bool = True, return_memory_info: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with scaled memory integration.

        Args:
            hidden_states: [batch_size, seq_len, hidden_dim]
            training: Whether in training mode
            return_memory_info: Return detailed memory stats

        Returns:
            Dictionary with updated hidden_states and optional memory info
        """
        batch_size, seq_len, hidden_dim = hidden_states.shape

        # Compute surprise scores
        surprise_scores = torch.sigmoid(self.surprise_projector(hidden_states).squeeze(-1))
        avg_surprise = surprise_scores.mean()

        # Update surprise history
        self.memory_bank.update_surprise_history(avg_surprise.item())

        # Memory storage decision
        if training or self.config.enable_test_time_learning:
            current_threshold = self.memory_bank.get_adaptive_threshold()

            if avg_surprise > current_threshold:
                # Store most surprising positions
                num_to_store = max(1, int(seq_len * 0.1))  # Store top 10% of positions
                top_surprise_indices = surprise_scores.mean(dim=0).topk(num_to_store).indices

                for idx in top_surprise_indices:
                    key_value = hidden_states[:, idx].mean(dim=0)  # Average across batch
                    importance = surprise_scores.mean(dim=0)[idx].item()
                    self.memory_bank.add_memory(key_value, key_value, importance)

        # Query memory
        retrieved_values, attention_weights = self.memory_bank.query_memory(
            hidden_states, k=self.config.fine_retrieval_k
        )

        # Aggregate retrieved memories
        if retrieved_values.shape[-1] == hidden_dim:  # Valid retrieval
            aggregated_memory = (retrieved_values * attention_weights.unsqueeze(-1)).sum(dim=2)
        else:
            aggregated_memory = torch.zeros_like(hidden_states)

        # Cross-attention with memory
        attended_memory, _ = self.memory_attention(
            hidden_states, aggregated_memory, aggregated_memory
        )

        # Gated integration
        gate = self.memory_gate(torch.cat([hidden_states, attended_memory], dim=-1))
        integrated_states = gate * attended_memory + (1 - gate) * hidden_states

        # Layer norm and residual connection
        output_states = self.layer_norm(integrated_states + hidden_states)

        # Step forward
        self.memory_bank.step()

        # Prepare return dict
        result = {"hidden_states": output_states}

        if return_memory_info:
            result["memory_info"] = {
                "avg_surprise": avg_surprise.item(),
                "current_threshold": self.memory_bank.get_adaptive_threshold(),
                "memory_stats": self.memory_bank.get_memory_stats(),
                "attention_weights": attention_weights,
            }

        return result


# Factory function
def create_scaled_mnemosyne_memory(
    memory_capacity: int = 1500000, memory_dim: int = 768, **kwargs
) -> ScaledMnemosyneMemoryLayer:
    """
    Factory function to create scaled Mnemosyne memory layer.

    Args:
        memory_capacity: Target memory capacity (default 1.5M)
        memory_dim: Memory dimension
        **kwargs: Additional configuration options

    Returns:
        Configured ScaledMnemosyneMemoryLayer
    """
    config = ScaledMnemosyneConfig(memory_capacity=memory_capacity, memory_dim=memory_dim, **kwargs)

    return ScaledMnemosyneMemoryLayer(config)


# Example usage and performance estimation
if __name__ == "__main__":
    # Test scaled memory
    config = ScaledMnemosyneConfig(
        memory_capacity=1500000,
        memory_dim=768,
        use_advanced_compression=True,
        use_hierarchical_memory=True,
    )

    memory_layer = ScaledMnemosyneMemoryLayer(config)

    # Estimate memory usage
    if config.use_product_quantization:
        # PQ: 8 subvectors * 1 byte per code = 8 bytes per vector
        bytes_per_vector = config.pq_subvectors
    elif config.use_advanced_compression:
        # PCA + quantization: 256 dims * 1 byte = 256 bytes per vector
        bytes_per_vector = config.pca_components
    else:
        # Full precision: 768 dims * 4 bytes = 3072 bytes per vector
        bytes_per_vector = config.memory_dim * 4

    total_memory_gb = (config.memory_capacity * bytes_per_vector * 2) / (
        1024**3
    )  # *2 for key+value

    print(f"Scaled Mnemosyne Memory Configuration:")
    print(f"  Capacity: {config.memory_capacity:,} vectors")
    print(f"  Storage per vector: {bytes_per_vector} bytes")
    print(f"  Total memory usage: {total_memory_gb:.2f} GB")
    print(f"  Compression ratio: {config.memory_dim * 4 / bytes_per_vector:.1f}x")
    print(f"  Hierarchical levels: {config.use_hierarchical_memory}")
    print(f"  Retrieval efficiency: {config.coarse_retrieval_k} -> {config.fine_retrieval_k}")

    # Test forward pass
    batch_size, seq_len = 2, 256
    hidden_states = torch.randn(batch_size, seq_len, config.memory_dim)

    output = memory_layer(hidden_states, training=True, return_memory_info=True)

    print(f"\nTest Results:")
    print(f"  Input shape: {hidden_states.shape}")
    print(f"  Output shape: {output['hidden_states'].shape}")
    print(f"  Memory stats: {output['memory_info']['memory_stats']}")
