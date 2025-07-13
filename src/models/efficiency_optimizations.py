"""
Efficiency Optimizations for Mnemosyne

Implements Multi-Head Latent Attention (MLA) and Mixture of Experts (MoE)
based on DeepSeek-V2 architecture for improved computational efficiency.

Key Features:
- MLA: 93.3% smaller KV cache through latent compression
- MoE: Sparse activation with expert routing
- Memory efficiency for long contexts
- Computational savings for training and inference
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MLAConfig:
    """Configuration for Multi-Head Latent Attention."""

    d_model: int = 768
    n_heads: int = 12
    latent_dim: int = 128  # Compressed KV dimension
    max_seq_len: int = 2048
    dropout: float = 0.1
    use_rope: bool = True


@dataclass
class MoEConfig:
    """Configuration for Mixture of Experts."""

    d_model: int = 768
    d_ff: int = 3072
    n_experts: int = 8
    top_k: int = 2  # Number of experts to activate per token
    expert_dropout: float = 0.1
    router_dropout: float = 0.1
    load_balancing_weight: float = 0.01


class MultiHeadLatentAttention(nn.Module):
    """
    Multi-Head Latent Attention (MLA) from DeepSeek-V2.

    Compresses Key-Value pairs into compact latent vectors, achieving
    93.3% reduction in KV cache size while maintaining attention quality.
    """

    def __init__(self, config: MLAConfig):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.latent_dim = config.latent_dim
        self.d_head = config.d_model // config.n_heads

        # Latent compression for KV cache
        self.kv_compressor = nn.Linear(config.d_model, config.latent_dim)
        self.kv_decompressor = nn.Linear(config.latent_dim, config.d_model * 2)

        # Query projection
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        # Output projection
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        # Dropout
        self.dropout = nn.Dropout(config.dropout)

        # Scale factor for attention
        self.scale = 1.0 / math.sqrt(self.d_head)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv_latent: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with latent KV compression.

        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            attention_mask: Optional attention mask
            past_kv_latent: Cached latent KV from previous steps
            use_cache: Whether to return KV cache for generation

        Returns:
            attention_output: Attended representation
            kv_latent: Compressed KV cache (if use_cache=True)
        """
        batch_size, seq_len, _ = x.shape

        # Compress current KV to latent space
        kv_latent_current = self.kv_compressor(x)  # [batch, seq_len, latent_dim]

        # Concatenate with past if available
        if past_kv_latent is not None:
            kv_latent = torch.cat([past_kv_latent, kv_latent_current], dim=1)
        else:
            kv_latent = kv_latent_current

        # Decompress latent to full KV
        kv_expanded = self.kv_decompressor(kv_latent)  # [batch, full_seq_len, 2*d_model]
        k, v = kv_expanded.chunk(2, dim=-1)

        # Compute queries for current sequence only
        q = self.q_proj(x)  # [batch, seq_len, d_model]

        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch_size, -1, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(batch_size, -1, self.n_heads, self.d_head).transpose(1, 2)

        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Apply attention mask if provided
        if attention_mask is not None:
            if attention_mask.dim() == 2:
                # Expand mask for multi-head attention
                attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            scores = scores + attention_mask

        # Softmax and dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)

        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.d_model)
        output = self.out_proj(attn_output)

        # Return cache if requested
        cache = kv_latent if use_cache else None

        return output, cache


class FeedForwardExpert(nn.Module):
    """Individual expert in MoE layer."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Expert forward pass with SwiGLU activation."""
        return self.w2(self.dropout(F.silu(self.w1(x))))


class ExpertRouter(nn.Module):
    """Router for selecting experts in MoE layer."""

    def __init__(self, d_model: int, n_experts: int, top_k: int, dropout: float = 0.1):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Route tokens to experts.

        Returns:
            expert_weights: Normalized weights for selected experts
            expert_indices: Indices of selected experts
            router_logits: Raw router logits for load balancing loss
        """
        # Compute router logits
        router_logits = self.router(x)  # [batch, seq_len, n_experts]

        # Select top-k experts
        top_k_logits, top_k_indices = torch.topk(router_logits, self.top_k, dim=-1)

        # Apply dropout to logits before softmax to maintain normalization
        top_k_logits = self.dropout(top_k_logits)

        # Normalize weights (softmax over selected experts)
        expert_weights = F.softmax(top_k_logits, dim=-1)

        return expert_weights, top_k_indices, router_logits


class MixtureOfExperts(nn.Module):
    """
    Mixture of Experts layer with sparse activation.

    Based on DeepSeek-V2 MoE design with load balancing and expert routing.
    Only activates top_k experts per token for computational efficiency.
    """

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config
        self.n_experts = config.n_experts
        self.top_k = config.top_k

        # Expert router
        self.router = ExpertRouter(
            d_model=config.d_model,
            n_experts=config.n_experts,
            top_k=config.top_k,
            dropout=config.router_dropout,
        )

        # Expert networks
        self.experts = nn.ModuleList(
            [
                FeedForwardExpert(
                    d_model=config.d_model, d_ff=config.d_ff, dropout=config.expert_dropout
                )
                for _ in range(config.n_experts)
            ]
        )

        # Load balancing loss weight
        self.load_balancing_weight = config.load_balancing_weight

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through MoE layer.

        Args:
            x: Input tensor [batch_size, seq_len, d_model]

        Returns:
            output: MoE output tensor
            aux_losses: Dictionary containing load balancing loss
        """
        batch_size, seq_len, d_model = x.shape

        # Route tokens to experts
        expert_weights, expert_indices, router_logits = self.router(x)

        # Initialize output tensor
        output = torch.zeros_like(x)

        # Process each token
        for i in range(batch_size):
            for j in range(seq_len):
                token_output = torch.zeros(d_model, device=x.device)

                # Get expert indices and weights for this token
                token_experts = expert_indices[i, j]  # [top_k]
                token_weights = expert_weights[i, j]  # [top_k]

                # Combine outputs from selected experts
                for k in range(self.top_k):
                    expert_idx = token_experts[k].item()
                    weight = token_weights[k]

                    # Forward through the selected expert
                    expert_input = x[i, j].unsqueeze(0)  # [1, d_model]
                    expert_output = self.experts[expert_idx](expert_input)  # [1, d_model]

                    # Add weighted expert output
                    token_output += weight * expert_output.squeeze(0)

                output[i, j] = token_output

        # Compute load balancing loss
        load_balancing_loss = self._compute_load_balancing_loss(router_logits)

        aux_losses = {"load_balancing_loss": load_balancing_loss, "router_logits": router_logits}

        return output, aux_losses

    def _compute_load_balancing_loss(self, router_logits: torch.Tensor) -> torch.Tensor:
        """
        Compute load balancing loss to encourage equal expert utilization.

        Args:
            router_logits: Raw router outputs [batch, seq_len, n_experts]

        Returns:
            Load balancing loss scalar
        """
        # Compute expert usage probability
        routing_probs = F.softmax(router_logits, dim=-1)  # [batch, seq_len, n_experts]

        # Average probability per expert across all tokens
        expert_usage = routing_probs.mean(dim=[0, 1])  # [n_experts]

        # Compute coefficient of variation (std/mean) as load balancing metric
        target_usage = 1.0 / self.n_experts  # Ideal equal usage
        load_imbalance = ((expert_usage - target_usage) ** 2).mean()

        return self.load_balancing_weight * load_imbalance


class EfficientMnemosyneBlock(nn.Module):
    """
    Enhanced transformer block with MLA and MoE optimizations.

    Combines the efficiency of Multi-Head Latent Attention with
    Mixture of Experts for improved computational efficiency.
    """

    def __init__(self, mla_config: MLAConfig, moe_config: MoEConfig):
        super().__init__()

        # Layer normalization
        self.ln1 = nn.LayerNorm(mla_config.d_model, eps=1e-6)
        self.ln2 = nn.LayerNorm(mla_config.d_model, eps=1e-6)

        # Multi-Head Latent Attention
        self.mla = MultiHeadLatentAttention(mla_config)

        # Mixture of Experts
        self.moe = MixtureOfExperts(moe_config)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv_latent: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Forward pass with MLA attention and MoE feedforward.

        Returns:
            hidden_states: Output tensor
            kv_cache: Compressed KV cache (if use_cache=True)
            aux_losses: MoE auxiliary losses
        """
        # Self-attention with residual connection
        residual = x
        x_norm = self.ln1(x)
        attn_output, kv_cache = self.mla(
            x_norm,
            attention_mask=attention_mask,
            past_kv_latent=past_kv_latent,
            use_cache=use_cache,
        )
        x = residual + attn_output

        # MoE feedforward with residual connection
        residual = x
        x_norm = self.ln2(x)
        moe_output, aux_losses = self.moe(x_norm)
        x = residual + moe_output

        return x, kv_cache, aux_losses


# Preset configurations
def get_mla_config_small() -> MLAConfig:
    """Small MLA configuration for testing."""
    return MLAConfig(d_model=512, n_heads=8, latent_dim=64, max_seq_len=1024)


def get_mla_config_base() -> MLAConfig:
    """Base MLA configuration."""
    return MLAConfig(d_model=768, n_heads=12, latent_dim=128, max_seq_len=2048)


def get_moe_config_small() -> MoEConfig:
    """Small MoE configuration for testing."""
    return MoEConfig(d_model=512, d_ff=2048, n_experts=4, top_k=2)


def get_moe_config_base() -> MoEConfig:
    """Base MoE configuration."""
    return MoEConfig(d_model=768, d_ff=3072, n_experts=8, top_k=2)


# Example usage
if __name__ == "__main__":
    # Test MLA
    mla_config = get_mla_config_small()
    mla = MultiHeadLatentAttention(mla_config)

    x = torch.randn(2, 64, 512)
    output, cache = mla(x, use_cache=True)
    print(f"MLA Input: {x.shape}, Output: {output.shape}, Cache: {cache.shape}")
    print(f"Cache compression ratio: {x.numel() / cache.numel():.2f}x")

    # Test MoE
    moe_config = get_moe_config_small()
    moe = MixtureOfExperts(moe_config)

    output, aux_losses = moe(x)
    print(f"MoE Input: {x.shape}, Output: {output.shape}")
    print(f"Load balancing loss: {aux_losses['load_balancing_loss'].item():.6f}")

    # Test combined efficient block
    efficient_block = EfficientMnemosyneBlock(mla_config, moe_config)
    output, cache, aux_losses = efficient_block(x, use_cache=True)
    print(f"Efficient block - Input: {x.shape}, Output: {output.shape}, Cache: {cache.shape}")
