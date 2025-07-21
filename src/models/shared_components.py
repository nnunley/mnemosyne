"""
Shared Neural Network Components

This module consolidates commonly used neural network components to eliminate
code duplication across the codebase. All models should import from this module
instead of implementing their own versions.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).

    A more efficient alternative to LayerNorm that normalizes using
    the root mean square of the inputs.

    Args:
        dim: The dimension to normalize over
        eps: Small epsilon for numerical stability
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMS normalization."""
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through RMSNorm."""
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


class RotaryPositionalEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE) for Transformer models.

    Applies rotary position embeddings to query and key tensors to encode
    position information more effectively than absolute position embeddings.

    Args:
        dim: Model dimension (must be even)
        max_seq_len: Maximum sequence length supported
        base: Base value for frequency calculation
    """

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Precompute rotation matrices
        self.register_buffer("cos_cached", None, persistent=False)
        self.register_buffer("sin_cached", None, persistent=False)
        self.register_buffer("cached_seq_len", torch.tensor(0), persistent=False)

    def _compute_rotation_matrices(
        self, seq_len: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute rotation matrices for given sequence length."""
        if seq_len > self.cached_seq_len:
            # Create frequency tensor
            inv_freq = 1.0 / (
                self.base ** (torch.arange(0, self.dim, 2, device=device).float() / self.dim)
            )

            # Create position tensor
            t = torch.arange(seq_len, device=device).float()

            # Compute frequencies
            freqs = torch.einsum("i,j->ij", t, inv_freq)

            # Create rotation matrices
            cos = torch.cos(freqs)
            sin = torch.sin(freqs)

            # Cache results
            self.cos_cached = cos
            self.sin_cached = sin
            self.cached_seq_len = seq_len

        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]

    def _apply_rotary_pos_emb(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """Apply rotary position embedding to input tensor."""
        # Split x into first and second half
        x1, x2 = x[..., : self.dim // 2], x[..., self.dim // 2 :]

        # Apply rotation
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary position embedding to query and key tensors.

        Args:
            q: Query tensor [batch_size, seq_len, num_heads, head_dim]
            k: Key tensor [batch_size, seq_len, num_heads, head_dim]

        Returns:
            Tuple of rotated query and key tensors
        """
        seq_len = q.shape[1]
        cos, sin = self._compute_rotation_matrices(seq_len, q.device)

        # Expand dimensions for broadcasting
        cos = cos[None, :, None, :]  # [1, seq_len, 1, dim//2]
        sin = sin[None, :, None, :]  # [1, seq_len, 1, dim//2]

        q_rot = self._apply_rotary_pos_emb(q, cos, sin)
        k_rot = self._apply_rotary_pos_emb(k, cos, sin)

        return q_rot, k_rot


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention with optional Grouped Query Attention (GQA) support.

    Implements both standard multi-head attention and grouped query attention
    for improved memory efficiency during inference.

    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        num_kv_heads: Number of key-value heads (for GQA). If None, uses num_heads
        dropout: Dropout probability
        bias: Whether to use bias in linear layers
        use_rope: Whether to apply rotary position embeddings
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        dropout: float = 0.1,
        bias: bool = True,
        use_rope: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = d_model // num_heads
        self.use_rope = use_rope

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        assert num_heads % self.num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"

        self.num_kv_groups = num_heads // self.num_kv_heads

        # Linear projections
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(d_model, d_model, bias=bias)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # RoPE if enabled
        if use_rope:
            self.rope = RotaryPositionalEmbedding(self.head_dim)
        else:
            self.rope = None

        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier uniform initialization."""
        for module in [self.q_proj, self.k_proj, self.v_proj, self.o_proj]:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        causal_mask: bool = True,
    ) -> torch.Tensor:
        """
        Forward pass through multi-head attention.

        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            attention_mask: Optional attention mask [batch_size, seq_len]
            causal_mask: Whether to apply causal masking

        Returns:
            Output tensor [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, _ = x.shape

        # Linear projections
        q = self.q_proj(x)  # [batch, seq_len, d_model]
        k = self.k_proj(x)  # [batch, seq_len, num_kv_heads * head_dim]
        v = self.v_proj(x)  # [batch, seq_len, num_kv_heads * head_dim]

        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE if enabled
        if self.rope is not None:
            # Reshape for RoPE
            q_rope = q.transpose(1, 2)  # [batch, seq_len, num_heads, head_dim]
            k_rope = k.transpose(1, 2)  # [batch, seq_len, num_kv_heads, head_dim]

            q_rope, k_rope = self.rope(q_rope, k_rope)

            q = q_rope.transpose(1, 2)  # [batch, num_heads, seq_len, head_dim]
            k = k_rope.transpose(1, 2)  # [batch, num_kv_heads, seq_len, head_dim]

        # Grouped Query Attention: repeat k,v if needed
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Apply causal mask
        if causal_mask:
            causal_mask_tensor = torch.triu(
                torch.ones(seq_len, seq_len, device=x.device), diagonal=1
            ).bool()
            scores = scores.masked_fill(causal_mask_tensor, float("-inf"))

        # Apply attention mask
        if attention_mask is not None:
            # Expand mask to match attention scores shape
            attention_mask = attention_mask[:, None, None, :]  # [batch, 1, 1, seq_len]
            scores = scores.masked_fill(~attention_mask, float("-inf"))

        # Apply softmax
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        out = torch.matmul(attn_weights, v)

        # Reshape and project output
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        out = self.o_proj(out)

        return out


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network with optional GLU activation.

    Implements the feed-forward component of Transformer blocks with support
    for different activation functions including SwiGLU.

    Args:
        d_model: Model dimension
        d_ff: Feed-forward dimension
        dropout: Dropout probability
        activation: Activation function ('relu', 'gelu', 'swish', 'swiglu')
        bias: Whether to use bias in linear layers
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "swiglu",
        bias: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.activation = activation

        if activation == "swiglu":
            # SwiGLU requires two linear layers for gating
            self.w1 = nn.Linear(d_model, d_ff, bias=bias)
            self.w2 = nn.Linear(d_ff, d_model, bias=bias)
            self.w3 = nn.Linear(d_model, d_ff, bias=bias)  # Gate projection
            self.activation_fn = F.silu
        else:
            # Standard feed-forward
            self.w1 = nn.Linear(d_model, d_ff, bias=bias)
            self.w2 = nn.Linear(d_ff, d_model, bias=bias)

            if activation == "relu":
                self.activation_fn = F.relu
            elif activation == "gelu":
                self.activation_fn = F.gelu
            elif activation == "swish":
                self.activation_fn = F.silu
            else:
                raise ValueError(f"Unsupported activation: {activation}")

        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier uniform initialization."""
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through feed-forward network.

        Args:
            x: Input tensor [batch_size, seq_len, d_model]

        Returns:
            Output tensor [batch_size, seq_len, d_model]
        """
        if self.activation == "swiglu":
            # SwiGLU: silu(W1(x)) * W3(x) -> W2
            gate = self.activation_fn(self.w1(x))
            hidden = gate * self.w3(x)
            output = self.w2(hidden)
        else:
            # Standard: activation(W1(x)) -> W2
            hidden = self.activation_fn(self.w1(x))
            output = self.w2(hidden)

        return self.dropout(output)


class TransformerBlock(nn.Module):
    """
    Standard Transformer block with attention and feed-forward layers.

    Implements a complete Transformer layer with residual connections,
    layer normalization, and optional pre/post-norm configurations.

    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        d_ff: Feed-forward dimension
        dropout: Dropout probability
        layer_norm_eps: Layer normalization epsilon
        norm_first: Whether to apply layer norm before sublayers (pre-norm)
        use_rope: Whether to use rotary position embeddings
        activation: Feed-forward activation function
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: Optional[int] = None,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-6,
        norm_first: bool = True,
        use_rope: bool = False,
        activation: str = "swiglu",
    ):
        super().__init__()
        self.d_model = d_model
        self.norm_first = norm_first
        d_ff = d_ff or 4 * d_model

        # Sub-layers
        self.self_attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            use_rope=use_rope,
        )
        self.feed_forward = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
        )

        # Layer normalization
        self.norm1 = RMSNorm(d_model, eps=layer_norm_eps)
        self.norm2 = RMSNorm(d_model, eps=layer_norm_eps)

        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        causal_mask: bool = True,
    ) -> torch.Tensor:
        """
        Forward pass through Transformer block.

        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            attention_mask: Optional attention mask
            causal_mask: Whether to apply causal masking

        Returns:
            Output tensor [batch_size, seq_len, d_model]
        """
        if self.norm_first:
            # Pre-norm: norm -> sublayer -> residual
            # Self-attention
            normed = self.norm1(x)
            attn_out = self.self_attn(normed, attention_mask, causal_mask)
            x = x + self.dropout(attn_out)

            # Feed-forward
            normed = self.norm2(x)
            ff_out = self.feed_forward(normed)
            x = x + self.dropout(ff_out)
        else:
            # Post-norm: sublayer -> residual -> norm
            # Self-attention
            attn_out = self.self_attn(x, attention_mask, causal_mask)
            x = self.norm1(x + self.dropout(attn_out))

            # Feed-forward
            ff_out = self.feed_forward(x)
            x = self.norm2(x + self.dropout(ff_out))

        return x


# Utility functions for component initialization
def create_transformer_stack(
    num_layers: int,
    d_model: int,
    num_heads: int,
    d_ff: Optional[int] = None,
    dropout: float = 0.1,
    **kwargs,
) -> nn.ModuleList:
    """
    Create a stack of Transformer blocks.

    Args:
        num_layers: Number of layers
        d_model: Model dimension
        num_heads: Number of attention heads
        d_ff: Feed-forward dimension
        dropout: Dropout probability
        **kwargs: Additional arguments for TransformerBlock

    Returns:
        ModuleList of TransformerBlock instances
    """
    layers = nn.ModuleList(
        [
            TransformerBlock(
                d_model=d_model, num_heads=num_heads, d_ff=d_ff, dropout=dropout, **kwargs
            )
            for _ in range(num_layers)
        ]
    )
    return layers


def count_parameters(model: nn.Module) -> int:
    """
    Count the total number of parameters in a model.

    Args:
        model: PyTorch model

    Returns:
        Total number of parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def initialize_weights(model: nn.Module, init_type: str = "xavier_uniform"):
    """
    Initialize model weights using specified initialization method.

    Args:
        model: PyTorch model
        init_type: Initialization method ('xavier_uniform', 'xavier_normal', 'kaiming_uniform', 'kaiming_normal')
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if init_type == "xavier_uniform":
                nn.init.xavier_uniform_(module.weight)
            elif init_type == "xavier_normal":
                nn.init.xavier_normal_(module.weight)
            elif init_type == "kaiming_uniform":
                nn.init.kaiming_uniform_(module.weight)
            elif init_type == "kaiming_normal":
                nn.init.kaiming_normal_(module.weight)

            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.LayerNorm, RMSNorm)):
            if hasattr(module, "weight") and module.weight is not None:
                nn.init.ones_(module.weight)
            if hasattr(module, "bias") and module.bias is not None:
                nn.init.zeros_(module.bias)
