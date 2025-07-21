"""Legacy components module - Refactored to use shared components.

This module has been refactored to eliminate code duplication by importing
from shared_components.py. All duplicate neural network components have been
consolidated into a single source of truth.

For new code, import directly from shared_components.py.
For backward compatibility, this module re-exports the shared components.
"""

# Legacy imports for backward compatibility
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# Import from shared components to maintain backward compatibility
from .shared_components import (
    FeedForward,
    MultiHeadAttention,
    RMSNorm,
    RotaryPositionalEmbedding,
    TransformerBlock,
    count_parameters,
    create_transformer_stack,
    initialize_weights,
)


class EmbeddingLayer(nn.Module):
    """Shared embedding layer with position embeddings."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        max_seq_len: int = 8192,
        dropout: float = 0.0,
        padding_idx: Optional[int] = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len

        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)

        # Position embeddings (learnable)
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)

        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize embedding weights."""
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)

    def forward(self, input_ids: Tensor, position_ids: Optional[Tensor] = None) -> Tensor:
        """Forward pass of embedding layer.

        Args:
            input_ids: Token indices [batch_size, seq_len]
            position_ids: Optional position indices [batch_size, seq_len]

        Returns:
            Embedded representations [batch_size, seq_len, embed_dim]
        """
        batch_size, seq_len = input_ids.shape

        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).expand(batch_size, -1)

        # Get embeddings
        token_embeds = self.token_embedding(input_ids)
        pos_embeds = self.position_embedding(position_ids)

        # Combine embeddings
        embeddings = token_embeds + pos_embeds

        return self.dropout(embeddings)


class OutputHead(nn.Module):
    """Shared output head for language modeling."""

    def __init__(
        self,
        embed_dim: int,
        vocab_size: int,
        bias: bool = False,
        tie_weights: bool = True,
        token_embedding: Optional[nn.Embedding] = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        self.tie_weights = tie_weights

        if tie_weights and token_embedding is not None:
            # Share weights with input embedding
            self.weight = token_embedding.weight
            self.output_projection = None
        else:
            # Separate output projection
            self.output_projection = nn.Linear(embed_dim, vocab_size, bias=bias)
            self.weight = None

        if not tie_weights and self.output_projection is not None:
            self._init_weights()

    def _init_weights(self):
        """Initialize output projection weights."""
        if self.output_projection is not None:
            nn.init.normal_(self.output_projection.weight, std=0.02)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Forward pass of output head.

        Args:
            hidden_states: Hidden representations [batch_size, seq_len, embed_dim]

        Returns:
            Logits over vocabulary [batch_size, seq_len, vocab_size]
        """
        if self.tie_weights and self.weight is not None:
            # Use tied weights
            logits = F.linear(hidden_states, self.weight)
        else:
            # Use separate projection
            logits = self.output_projection(hidden_states)

        return logits


def create_model_from_config(config: Dict[str, Any]) -> nn.Module:
    """Factory function to create models from configuration dictionaries.

    Args:
        config: Configuration dictionary containing model parameters

    Returns:
        Instantiated model

    Raises:
        ValueError: If model type is not supported
    """
    model_type = config.get("type", "transformer")

    if model_type == "transformer":
        from .sedd_model import SEDDModel

        return SEDDModel(config)
    elif model_type == "gpt2":
        from transformers import GPT2Config, GPT2Model

        gpt_config = GPT2Config(**config.get("gpt2_params", {}))
        return GPT2Model(gpt_config)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


# Backward compatibility aliases
LegacyRMSNorm = RMSNorm
LegacyMultiHeadAttention = MultiHeadAttention
LegacyFeedForward = FeedForward
LegacyTransformerBlock = TransformerBlock

# Export all components for backward compatibility
__all__ = [
    "RMSNorm",
    "RotaryPositionalEmbedding",
    "MultiHeadAttention",
    "FeedForward",
    "TransformerBlock",
    "EmbeddingLayer",
    "OutputHead",
    "create_model_from_config",
    "create_transformer_stack",
    "count_parameters",
    "initialize_weights",
    # Backward compatibility aliases
    "LegacyRMSNorm",
    "LegacyMultiHeadAttention",
    "LegacyFeedForward",
    "LegacyTransformerBlock",
]
