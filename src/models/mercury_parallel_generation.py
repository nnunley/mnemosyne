"""
Mercury-Inspired Parallel Token Generation

Implements ultra-fast parallel generation techniques from the Mercury paper.
Key innovations:
- Coarse-to-fine generation strategy
- Parallel decoding across sequence positions
- Efficient caching mechanisms
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MercuryConfig:
    """Configuration for Mercury parallel generation."""

    # Parallel generation settings
    parallel_decode_steps: int = 8  # Number of parallel refinement steps
    coarse_to_fine_levels: int = 3  # Hierarchical generation levels

    # Caching and efficiency
    use_kv_cache: bool = True
    cache_compression_ratio: float = 0.5  # Inspired by MLA

    # Generation parameters
    temperature_schedule: str = "adaptive"  # adaptive, linear, constant
    initial_temperature: float = 1.5
    final_temperature: float = 0.1

    # Speed optimizations
    batch_parallel: bool = True
    speculative_tokens: int = 4  # Number of tokens to generate speculatively


class ParallelAttentionCache:
    """
    Efficient attention cache for parallel generation.
    Inspired by DeepSeek-V2's MLA compression.
    """

    def __init__(self, config: MercuryConfig, max_seq_len: int, d_model: int):
        self.config = config
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.compressed_dim = int(d_model * config.cache_compression_ratio)

        # Compression layers (MLA-inspired)
        self.key_compressor = nn.Linear(d_model, self.compressed_dim)
        self.value_compressor = nn.Linear(d_model, self.compressed_dim)
        self.key_decompressor = nn.Linear(self.compressed_dim, d_model)
        self.value_decompressor = nn.Linear(self.compressed_dim, d_model)

        # Cache storage
        self.reset()

    def reset(self):
        """Reset cache for new generation."""
        self.compressed_keys = []
        self.compressed_values = []
        self.positions = []

    def update(self, keys: torch.Tensor, values: torch.Tensor, positions: List[int]):
        """Update cache with new key-value pairs."""
        if self.config.use_kv_cache:
            # Compress before storing
            compressed_k = self.key_compressor(keys)
            compressed_v = self.value_compressor(values)

            self.compressed_keys.append(compressed_k)
            self.compressed_values.append(compressed_v)
            self.positions.extend(positions)

    def get(self, positions: Optional[List[int]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retrieve cached key-value pairs."""
        if not self.compressed_keys:
            return None, None

        # Concatenate all cached values
        all_keys = torch.cat(self.compressed_keys, dim=1)
        all_values = torch.cat(self.compressed_values, dim=1)

        # Decompress
        keys = self.key_decompressor(all_keys)
        values = self.value_decompressor(all_values)

        if positions is not None:
            # Return only requested positions
            mask = torch.tensor([p in positions for p in self.positions])
            keys = keys[:, mask]
            values = values[:, mask]

        return keys, values


class CoarseToFineGenerator(nn.Module):
    """
    Implements Mercury's coarse-to-fine generation strategy.
    Generates rough drafts then refines them in parallel.
    """

    def __init__(self, config: MercuryConfig, vocab_size: int, d_model: int):
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        self.d_model = d_model

        # Hierarchical predictors for different granularities
        self.coarse_predictor = nn.Linear(d_model, vocab_size // 10)  # Rough categories
        self.medium_predictor = nn.Linear(d_model, vocab_size // 2)  # Refined groups
        self.fine_predictor = nn.Linear(d_model, vocab_size)  # Final tokens

        # Refinement networks
        self.coarse_to_medium = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, batch_first=True
        )
        self.medium_to_fine = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, batch_first=True)

        # Temperature controller
        self.temp_controller = nn.Linear(d_model, 1)

    def forward(self, hidden_states: torch.Tensor, level: int = 0) -> torch.Tensor:
        """
        Generate tokens at specified granularity level.

        Args:
            hidden_states: Input hidden states
            level: 0=coarse, 1=medium, 2=fine

        Returns:
            Token predictions at specified level
        """
        if level == 0:
            # Coarse generation (rough sketch)
            coarse_logits = self.coarse_predictor(hidden_states)
            return coarse_logits

        elif level == 1:
            # Medium refinement
            refined = self.coarse_to_medium(hidden_states)
            medium_logits = self.medium_predictor(refined)
            return medium_logits

        else:  # level == 2
            # Fine-grained generation
            refined = self.coarse_to_medium(hidden_states)
            refined = self.medium_to_fine(refined)
            fine_logits = self.fine_predictor(refined)

            # Adaptive temperature
            if self.config.temperature_schedule == "adaptive":
                temp = torch.sigmoid(self.temp_controller(refined.mean(dim=1, keepdim=True)))
                temp = self.config.final_temperature + temp * (
                    self.config.initial_temperature - self.config.final_temperature
                )
                fine_logits = fine_logits / temp

            return fine_logits

    def parallel_refine(
        self, coarse_tokens: torch.Tensor, hidden_states: torch.Tensor, num_steps: int
    ) -> torch.Tensor:
        """
        Refine coarse tokens in parallel across positions.

        Args:
            coarse_tokens: Initial rough tokens
            hidden_states: Hidden representations
            num_steps: Number of refinement iterations

        Returns:
            Refined token sequences
        """
        current_tokens = coarse_tokens

        for step in range(num_steps):
            # Get embeddings of current tokens
            # (In full implementation, this would use the main model's embeddings)

            # Refine all positions in parallel
            refined_hidden = hidden_states + 0.1 * step  # Simple iteration encoding

            # Generate refined predictions
            if step < num_steps // 2:
                logits = self.forward(refined_hidden, level=1)
            else:
                logits = self.forward(refined_hidden, level=2)

            # Update tokens (keeping some stability)
            new_tokens = torch.argmax(logits, dim=-1)

            # Blend old and new based on confidence
            confidence = torch.max(F.softmax(logits, dim=-1), dim=-1)[0]
            mask = (confidence > 0.8).float().unsqueeze(-1)

            current_tokens = (mask * new_tokens + (1 - mask) * current_tokens).long()

        return current_tokens


class MercuryParallelDecoder(nn.Module):
    """
    Main Mercury-inspired parallel decoding module.
    Generates multiple tokens simultaneously with high efficiency.
    """

    def __init__(self, config: MercuryConfig, base_model: nn.Module, vocab_size: int, d_model: int):
        super().__init__()
        self.config = config
        self.base_model = base_model
        self.vocab_size = vocab_size
        self.d_model = d_model

        # Parallel generation components
        self.coarse_to_fine = CoarseToFineGenerator(config, vocab_size, d_model)
        self.attention_cache = ParallelAttentionCache(config, 2048, d_model)

        # Speculative generation head
        self.speculative_head = nn.Linear(d_model, vocab_size * config.speculative_tokens)

    @torch.no_grad()
    def generate_parallel(
        self, input_ids: torch.Tensor, max_new_tokens: int, **kwargs
    ) -> torch.Tensor:
        """
        Generate tokens in parallel using Mercury strategy.

        Args:
            input_ids: Input token IDs
            max_new_tokens: Maximum tokens to generate

        Returns:
            Generated token sequences
        """
        device = input_ids.device
        batch_size, seq_len = input_ids.shape

        # Reset cache
        self.attention_cache.reset()

        # Initial encoding
        hidden_states = self.base_model(input_ids, output_hidden_states=True).hidden_states[-1]

        generated_tokens = []

        # Generate in chunks for parallel efficiency
        chunk_size = self.config.speculative_tokens
        num_chunks = (max_new_tokens + chunk_size - 1) // chunk_size

        for chunk_idx in range(num_chunks):
            # Phase 1: Coarse generation for entire chunk
            coarse_logits = self.coarse_to_fine(hidden_states, level=0)
            coarse_tokens = torch.argmax(coarse_logits, dim=-1)

            # Phase 2: Parallel refinement
            refined_tokens = self.coarse_to_fine.parallel_refine(
                coarse_tokens[:, -chunk_size:],
                hidden_states[:, -chunk_size:],
                num_steps=self.config.parallel_decode_steps,
            )

            # Phase 3: Speculative generation for next positions
            if self.config.batch_parallel and chunk_idx < num_chunks - 1:
                spec_logits = self.speculative_head(hidden_states[:, -1:])
                spec_logits = spec_logits.view(batch_size, chunk_size, self.vocab_size)
                spec_tokens = torch.argmax(spec_logits, dim=-1)

                # Verify speculative tokens in parallel
                # (In full implementation, would verify against model)
                refined_tokens = torch.cat([refined_tokens, spec_tokens], dim=1)

            generated_tokens.append(refined_tokens)

            # Update hidden states for next iteration
            # (Simplified - in practice would run through model)
            new_hidden = hidden_states[:, -1:].repeat(1, refined_tokens.size(1), 1)
            hidden_states = torch.cat([hidden_states, new_hidden], dim=1)

        # Concatenate all generated tokens
        all_tokens = torch.cat(generated_tokens, dim=1)[:, :max_new_tokens]

        return torch.cat([input_ids, all_tokens], dim=1)

    def compute_generation_speed(self, seq_len: int, generation_time: float) -> float:
        """Calculate tokens per second."""
        return seq_len / generation_time


class MercurySpeedBenchmark:
    """Utilities for benchmarking generation speed."""

    @staticmethod
    def compare_methods(
        model: nn.Module, input_ids: torch.Tensor, max_new_tokens: int = 128
    ) -> Dict[str, float]:
        """Compare different generation methods."""
        import time

        results = {}

        # Test Mercury parallel generation
        if hasattr(model, "generate_parallel"):
            start = time.time()
            _ = model.generate_parallel(input_ids, max_new_tokens)
            mercury_time = time.time() - start
            results["mercury_parallel"] = max_new_tokens / mercury_time

        # Test sequential generation (baseline)
        if hasattr(model, "generate"):
            start = time.time()
            _ = model.generate(input_ids, max_length=input_ids.size(1) + max_new_tokens)
            sequential_time = time.time() - start
            results["sequential"] = max_new_tokens / sequential_time

        return results


# Example usage and testing
if __name__ == "__main__":
    # Test configuration
    config = MercuryConfig(parallel_decode_steps=4, coarse_to_fine_levels=3, speculative_tokens=4)

    # Mock base model
    class MockModel(nn.Module):
        def __init__(self, vocab_size, d_model):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, d_model)
            self.transformer = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model, 8, batch_first=True), num_layers=2
            )

        def forward(self, input_ids, output_hidden_states=False):
            x = self.embedding(input_ids)
            x = self.transformer(x)

            if output_hidden_states:
                return type("Output", (), {"hidden_states": [x]})()
            return x

    # Create Mercury decoder
    base_model = MockModel(vocab_size=1000, d_model=512)
    mercury = MercuryParallelDecoder(
        config=config, base_model=base_model, vocab_size=1000, d_model=512
    )

    # Test generation
    input_ids = torch.randint(0, 1000, (2, 10))
    output = mercury.generate_parallel(input_ids, max_new_tokens=20)

    print(f"Input shape: {input_ids.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Generated {output.shape[1] - input_ids.shape[1]} new tokens")
