"""Shared components for transformer-based models.

This module contains reusable building blocks that are shared across
different model implementations to reduce code duplication.
"""

import math
from typing import Optional, Tuple, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RotaryPositionalEmbedding(nn.Module):
    """Rotary positional embeddings (RoPE) for transformer models."""
    
    def __init__(self, dim: int, max_seq_len: int = 8192, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        # Precompute frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        
        # Precompute positional embeddings for common sequence lengths
        self._precompute_embeddings(max_seq_len)
    
    def _precompute_embeddings(self, seq_len: int):
        """Precompute sin/cos embeddings for efficiency."""
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer('cos_cached', emb.cos()[None, :, None, :])
        self.register_buffer('sin_cached', emb.sin()[None, :, None, :])
    
    def forward(self, x: Tensor, seq_len: Optional[int] = None) -> Tensor:
        """Apply rotary embeddings to input tensor.
        
        Args:
            x: Input tensor [batch, seq_len, num_heads, head_dim]
            seq_len: Optional sequence length override
            
        Returns:
            Tensor with rotary embeddings applied
        """
        if seq_len is None:
            seq_len = x.shape[1]
        
        if seq_len > self.max_seq_len:
            self._precompute_embeddings(seq_len)
        
        return self._apply_rotary_emb(x, self.cos_cached[:, :seq_len], self.sin_cached[:, :seq_len])
    
    @staticmethod
    def _apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        """Apply rotary embeddings using precomputed sin/cos."""
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2 * sin + x1 * cos, x1 * sin + x2 * cos), dim=-1)


class MultiHeadAttention(nn.Module):
    """Shared multi-head attention implementation with various optimizations."""
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        use_flash_attention: bool = False,
        use_rotary: bool = True,
        max_seq_len: int = 8192
    ):
        super().__init__()
        assert embed_dim % num_heads == 0
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.use_flash_attention = use_flash_attention
        
        # Projections
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        
        # Optional components
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.rotary = RotaryPositionalEmbedding(self.head_dim, max_seq_len) if use_rotary else None
    
    def forward(
        self,
        x: Tensor,
        key_value: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        is_causal: bool = False
    ) -> Tensor:
        """Forward pass of multi-head attention.
        
        Args:
            x: Input tensor [batch, seq_len, embed_dim]
            key_value: Optional key/value tensor for cross-attention
            attention_mask: Optional attention mask
            is_causal: Whether to use causal masking
            
        Returns:
            Output tensor [batch, seq_len, embed_dim]
        """
        batch_size, seq_len, _ = x.shape
        
        # Compute Q, K, V
        q = self.q_proj(x)
        if key_value is not None:
            k = self.k_proj(key_value)
            v = self.v_proj(key_value)
        else:
            k = self.k_proj(x)
            v = self.v_proj(x)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply rotary embeddings if enabled
        if self.rotary is not None:
            q = self.rotary(q.transpose(1, 2), seq_len).transpose(1, 2)
            k = self.rotary(k.transpose(1, 2), k.shape[2]).transpose(1, 2)
        
        # Compute attention
        if self.use_flash_attention and hasattr(F, 'scaled_dot_product_attention'):
            # Use PyTorch 2.0+ flash attention
            attn_output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attention_mask,
                dropout_p=self.dropout.p if self.training else 0.0,
                is_causal=is_causal
            )
        else:
            # Standard attention
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            
            if attention_mask is not None:
                scores = scores.masked_fill(attention_mask == 0, -1e9)
            
            if is_causal:
                causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
                scores = scores.masked_fill(causal_mask, -1e9)
            
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            attn_output = torch.matmul(attn_weights, v)
        
        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        return self.out_proj(attn_output)


class FeedForward(nn.Module):
    """Shared feed-forward network with various activation functions."""
    
    def __init__(
        self,
        embed_dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        activation: str = 'gelu',
        use_glu: bool = False
    ):
        super().__init__()
        hidden_dim = hidden_dim or 4 * embed_dim
        
        self.use_glu = use_glu
        self.activation = self._get_activation(activation)
        
        if use_glu:
            # GLU variant (e.g., SwiGLU)
            self.w1 = nn.Linear(embed_dim, hidden_dim, bias=False)
            self.w2 = nn.Linear(embed_dim, hidden_dim, bias=False)
            self.w3 = nn.Linear(hidden_dim, embed_dim, bias=False)
        else:
            # Standard FFN
            self.w1 = nn.Linear(embed_dim, hidden_dim)
            self.w2 = nn.Linear(hidden_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def _get_activation(self, name: str):
        """Get activation function by name."""
        activations = {
            'relu': F.relu,
            'gelu': F.gelu,
            'silu': F.silu,
            'tanh': torch.tanh,
        }
        return activations.get(name, F.gelu)
    
    def forward(self, x: Tensor) -> Tensor:
        """Forward pass of feed-forward network."""
        if self.use_glu:
            # GLU: (W1(x) * activation(W2(x))) @ W3
            return self.dropout(self.w3(self.activation(self.w1(x)) * self.w2(x)))
        else:
            # Standard: W2(activation(W1(x)))
            return self.dropout(self.w2(self.activation(self.w1(x))))


class TransformerBlock(nn.Module):
    """Shared transformer block with pre/post normalization options."""
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        activation: str = 'gelu',
        norm_type: str = 'layernorm',
        pre_norm: bool = True,
        use_flash_attention: bool = False,
        use_rotary: bool = True,
        use_glu: bool = False
    ):
        super().__init__()
        self.pre_norm = pre_norm
        
        # Normalization layers
        norm_class = self._get_norm_class(norm_type)
        self.norm1 = norm_class(embed_dim)
        self.norm2 = norm_class(embed_dim)
        
        # Core components
        self.attn = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=attn_dropout,
            use_flash_attention=use_flash_attention,
            use_rotary=use_rotary
        )
        
        self.ffn = FeedForward(
            embed_dim=embed_dim,
            hidden_dim=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation=activation,
            use_glu=use_glu
        )
        
        # Dropout for residual connections
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def _get_norm_class(self, norm_type: str):
        """Get normalization class by name."""
        norms = {
            'layernorm': nn.LayerNorm,
            'rmsnorm': RMSNorm,  # Define below
        }
        return norms.get(norm_type, nn.LayerNorm)
    
    def forward(
        self,
        x: Tensor,
        attention_mask: Optional[Tensor] = None,
        is_causal: bool = False
    ) -> Tensor:
        """Forward pass of transformer block."""
        if self.pre_norm:
            # Pre-normalization
            x = x + self.dropout(self.attn(self.norm1(x), attention_mask=attention_mask, is_causal=is_causal))
            x = x + self.dropout(self.ffn(self.norm2(x)))
        else:
            # Post-normalization
            x = self.norm1(x + self.dropout(self.attn(x, attention_mask=attention_mask, is_causal=is_causal)))
            x = self.norm2(x + self.dropout(self.ffn(x)))
        
        return x


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x: Tensor) -> Tensor:
        """Apply RMS normalization."""
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class EmbeddingLayer(nn.Module):
    """Shared embedding layer with position embeddings."""
    
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        max_seq_len: int = 8192,
        dropout: float = 0.0,
        use_positional: bool = True,
        positional_type: str = 'learned'
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.use_positional = use_positional
        
        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Position embeddings
        if use_positional:
            if positional_type == 'learned':
                self.pos_embedding = nn.Embedding(max_seq_len, embed_dim)
            elif positional_type == 'sinusoidal':
                self.register_buffer('pos_embedding', self._create_sinusoidal_embeddings(max_seq_len, embed_dim))
            else:
                raise ValueError(f"Unknown positional type: {positional_type}")
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        # Initialize weights
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
    
    def _create_sinusoidal_embeddings(self, max_len: int, dim: int) -> Tensor:
        """Create sinusoidal position embeddings."""
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        
        div_term = torch.exp(torch.arange(0, dim, 2).float() * -(math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        return pe.unsqueeze(0)
    
    def forward(self, input_ids: Tensor) -> Tensor:
        """Embed input tokens with optional position embeddings."""
        seq_len = input_ids.shape[1]
        
        # Token embeddings
        x = self.token_embedding(input_ids)
        
        # Add position embeddings
        if self.use_positional:
            if isinstance(self.pos_embedding, nn.Embedding):
                positions = torch.arange(seq_len, device=input_ids.device)
                x = x + self.pos_embedding(positions).unsqueeze(0)
            else:
                x = x + self.pos_embedding[:, :seq_len]
        
        return self.dropout(x)


class TransformerStack(nn.Module):
    """Stack of transformer blocks with shared configuration."""
    
    def __init__(
        self,
        num_layers: int,
        embed_dim: int,
        num_heads: int,
        **block_kwargs
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                **block_kwargs
            )
            for _ in range(num_layers)
        ])
    
    def forward(
        self,
        x: Tensor,
        attention_mask: Optional[Tensor] = None,
        is_causal: bool = False
    ) -> Tensor:
        """Forward pass through all transformer blocks."""
        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask, is_causal=is_causal)
        return x


def create_model_from_config(config: Dict[str, Any]) -> nn.Module:
    """Factory function to create models from configuration."""
    model_type = config.get('model_type', 'transformer')
    
    if model_type == 'transformer':
        return TransformerStack(
            num_layers=config['num_layers'],
            embed_dim=config['embed_dim'],
            num_heads=config['num_heads'],
            mlp_ratio=config.get('mlp_ratio', 4.0),
            dropout=config.get('dropout', 0.0),
            activation=config.get('activation', 'gelu'),
            norm_type=config.get('norm_type', 'layernorm'),
            pre_norm=config.get('pre_norm', True),
            use_flash_attention=config.get('use_flash_attention', False),
            use_rotary=config.get('use_rotary', True),
            use_glu=config.get('use_glu', False)
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")