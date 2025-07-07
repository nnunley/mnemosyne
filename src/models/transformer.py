"""
Minimal Transformer implementation for Mercury diffusion model.
Following KISS principle - basic transformer with diffusion conditioning.
"""

import math
from typing import Optional

import torch
import torch.nn as nn


class TransformerLayer(nn.Module):
    """
    Single transformer layer with self-attention and feedforward.
    Minimal implementation for proof-of-concept.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        """
        Initialize transformer layer.

        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads

        # Multi-head self-attention
        self.self_attention = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )

        # Feedforward network
        self.feedforward = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through transformer layer.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Output tensor of same shape as input
        """
        # Self-attention with residual connection
        attn_output, _ = self.self_attention(x, x, x)
        x = self.norm1(x + self.dropout(attn_output))

        # Feedforward with residual connection
        ff_output = self.feedforward(x)
        x = self.norm2(x + ff_output)

        return x


class MercuryTransformer(nn.Module):
    """
    Minimal transformer backbone for Mercury diffusion model.
    Includes timestep conditioning for diffusion process.
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        d_model: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        max_seq_len: int = 1024,
        dropout: float = 0.1,
    ):
        """
        Initialize Mercury transformer.

        Args:
            vocab_size: Vocabulary size
            d_model: Model dimension
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            max_seq_len: Maximum sequence length
            dropout: Dropout probability
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len

        # Token embeddings
        self.token_embeddings = nn.Embedding(vocab_size, d_model)

        # Positional embeddings
        self.pos_embeddings = nn.Embedding(max_seq_len, d_model)

        # Timestep embeddings for diffusion conditioning
        self.timestep_embeddings = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Transformer layers
        self.layers = nn.ModuleList(
            [TransformerLayer(d_model, num_heads, dropout) for _ in range(num_layers)]
        )

        # Output projection to vocabulary
        self.output_projection = nn.Linear(d_model, vocab_size)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Initialize parameters
        self._init_parameters()

    def _init_parameters(self):
        """Initialize model parameters."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    def _get_timestep_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Create sinusoidal timestep embeddings for diffusion conditioning.

        Args:
            timesteps: Timestep tensor of shape (batch_size,)

        Returns:
            Timestep embeddings of shape (batch_size, d_model)
        """
        half_dim = self.d_model // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
        emb = timesteps[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

        # Handle odd d_model
        if self.d_model % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)

        return emb

    def forward(
        self, input_ids: torch.Tensor, timesteps: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through Mercury transformer.

        Args:
            input_ids: Token IDs of shape (batch_size, seq_len)
            timesteps: Diffusion timesteps of shape (batch_size,)

        Returns:
            Logits of shape (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Token embeddings
        token_emb = self.token_embeddings(input_ids)

        # Positional embeddings
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        pos_emb = self.pos_embeddings(positions)

        # Combine token and positional embeddings
        x = token_emb + pos_emb

        # Add timestep conditioning if provided
        if timesteps is not None:
            timestep_emb = self._get_timestep_embedding(timesteps)
            timestep_emb = self.timestep_embeddings(timestep_emb)
            # Add timestep embedding to each position
            x = x + timestep_emb.unsqueeze(1)

        # Apply dropout
        x = self.dropout(x)

        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x)

        # Project to vocabulary
        logits = self.output_projection(x)

        return logits
