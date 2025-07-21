"""
Mnemosyne Model Architecture

Integrates discrete diffusion with transformer backbone for the first phase.
This will be extended with memory, parallel generation, and other features in later phases.
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import DeviceManager
from .discrete_diffusion_base import DiffusionConfig, DiscreteDiffusionBase
from .efficiency_optimizations import (
    EfficientMnemosyneBlock,
    MLAConfig,
    MoEConfig,
    get_mla_config_base,
    get_mla_config_small,
    get_moe_config_base,
    get_moe_config_small,
)
from .mnemosyne_memory_integrated import (
    HierarchicalTitansMemory,
    IntegratedTitansConfig,
    MnemosyneMemoryLayer,
)


@dataclass
class MnemosyneConfig:
    """Configuration for the Mnemosyne model."""

    # Model dimensions
    vocab_size: int = 50257
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    d_ff: int = 3072
    max_seq_len: int = 2048

    # Diffusion settings
    diffusion_config: DiffusionConfig = None

    # Architecture choices
    use_rotary_embeddings: bool = True
    use_flash_attention: bool = True
    dropout: float = 0.1

    # Phase 2+ features
    use_memory: bool = False
    memory_config: Optional[IntegratedTitansConfig] = None
    memory_layers: List[int] = None  # Which layers to add memory to
    use_parallel_generation: bool = False

    # Phase 3 efficiency features
    use_mla: bool = False  # Multi-Head Latent Attention
    use_moe: bool = False  # Mixture of Experts
    mla_config: Optional[MLAConfig] = None
    moe_config: Optional[MoEConfig] = None
    efficient_layers: List[int] = None  # Which layers to make efficient

    def __post_init__(self):
        if self.diffusion_config is None:
            self.diffusion_config = DiffusionConfig(
                vocab_size=self.vocab_size,
                max_timesteps=1000,
                schedule_type="cosine",
                loss_type="score_entropy",
            )

        # Initialize memory config if using memory
        if self.use_memory and self.memory_config is None:
            self.memory_config = IntegratedTitansConfig(
                memory_dim=self.d_model, memory_heads=self.n_heads, enable_test_time_learning=True
            )

        # Default memory layers: every 3rd layer
        if self.use_memory and self.memory_layers is None:
            self.memory_layers = list(range(2, self.n_layers, 3))

        # Initialize efficiency configs if using MLA/MoE
        if self.use_mla and self.mla_config is None:
            self.mla_config = MLAConfig(
                d_model=self.d_model,
                n_heads=self.n_heads,
                latent_dim=self.d_model // 6,  # Good compression ratio
                max_seq_len=self.max_seq_len,
            )

        if self.use_moe and self.moe_config is None:
            self.moe_config = MoEConfig(d_model=self.d_model, d_ff=self.d_ff, n_experts=8, top_k=2)

        # Default efficient layers: middle layers for best efficiency/quality tradeoff
        if (self.use_mla or self.use_moe) and self.efficient_layers is None:
            # Use middle layers (avoid first and last few layers)
            start_layer = max(1, self.n_layers // 4)
            end_layer = min(self.n_layers - 1, 3 * self.n_layers // 4)
            self.efficient_layers = list(range(start_layer, end_layer, 2))


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) for better length generalization."""

    def __init__(self, dim: int, max_seq_len: int = 2048, base: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Precompute frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

        # Precompute position indices
        t = torch.arange(max_seq_len).float()
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)

        # Create rotation matrices
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos())
        self.register_buffer("sin_cached", emb.sin())

    def forward(self, x: torch.Tensor, seq_len: Optional[int] = None) -> torch.Tensor:
        """Apply rotary embeddings to input tensor.

        Args:
            x: Input tensor of shape [batch, seq_len, n_heads, d_head]
            seq_len: Sequence length (optional, inferred from x if not provided)
        """
        if seq_len is None:
            seq_len = x.shape[1]

        # Get relevant portion of precomputed values
        cos = self.cos_cached[:seq_len, :].unsqueeze(0).unsqueeze(2)  # [1, seq_len, 1, dim]
        sin = self.sin_cached[:seq_len, :].unsqueeze(0).unsqueeze(2)  # [1, seq_len, 1, dim]

        # Apply rotation
        x1, x2 = x.chunk(2, dim=-1)
        x_rot = torch.cat((-x2, x1), dim=-1)

        x_embed = x * cos + x_rot * sin
        return x_embed


class MnemosyneAttention(nn.Module):
    """Multi-head attention with optional Flash Attention and RoPE."""

    def __init__(self, config: MnemosyneConfig):
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.d_head = config.d_model // config.n_heads

        # QKV projections
        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        # Rotary embeddings
        if config.use_rotary_embeddings:
            self.rope = RotaryPositionalEmbedding(self.d_head, config.max_seq_len)

        self.dropout = nn.Dropout(config.dropout)
        self.scale = 1.0 / math.sqrt(self.d_head)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Forward pass with optional caching for generation."""
        batch_size, seq_len, _ = x.shape

        # Compute QKV
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        # Apply rotary embeddings
        if self.config.use_rotary_embeddings:
            q = self.rope(q.transpose(1, 2), seq_len).transpose(1, 2)
            k = self.rope(k.transpose(1, 2), seq_len).transpose(1, 2)

        # Handle cached keys/values for generation
        if use_cache and past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Apply attention mask
        if attention_mask is not None:
            scores = scores + attention_mask

        # Softmax and dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)

        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.config.d_model)
        output = self.out_proj(attn_output)

        # Prepare cache for generation
        present_key_value = (k, v) if use_cache else None

        return output, present_key_value


class MnemosyneBlock(nn.Module):
    """Transformer block with pre-normalization."""

    def __init__(self, config: MnemosyneConfig):
        super().__init__()
        self.config = config

        # Layer normalization
        self.ln1 = nn.LayerNorm(config.d_model, eps=1e-6)
        self.ln2 = nn.LayerNorm(config.d_model, eps=1e-6)

        # Attention and FFN
        self.attention = MnemosyneAttention(config)
        self.ffn = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Forward pass with residual connections."""
        # Self-attention with residual
        residual = x
        x = self.ln1(x)
        attn_output, present_key_value = self.attention(
            x, attention_mask, use_cache, past_key_value
        )
        x = residual + attn_output

        # FFN with residual
        residual = x
        x = self.ln2(x)
        x = residual + self.ffn(x)

        return x, present_key_value


class TimestepEmbedding(nn.Module):
    """Timestep embedding for diffusion models."""

    def __init__(self, d_model: int, max_timesteps: int = 1000):
        super().__init__()
        self.d_model = d_model
        self.max_timesteps = max_timesteps

        # Sinusoidal embedding
        half_dim = d_model // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim) * -emb)
        self.register_buffer("emb", emb)

        # Projection layers
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.SiLU(), nn.Linear(d_model * 4, d_model)
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Embed timesteps."""
        # Scale timesteps
        timesteps = timesteps.float() / self.max_timesteps

        # Apply sinusoidal embedding
        emb = timesteps.unsqueeze(-1) * self.emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

        # Project through MLP
        return self.mlp(emb)


class MnemosyneModel(nn.Module):
    """
    Main Mnemosyne model combining transformer architecture with discrete diffusion.

    Phase 1: Basic transformer + diffusion
    Phase 2+: Will add memory, parallel generation, MoE, etc.
    """

    def __init__(self, config: MnemosyneConfig):
        super().__init__()
        self.config = config

        # Token embeddings
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)

        # Timestep embeddings for diffusion
        self.timestep_embedding = TimestepEmbedding(
            config.d_model, config.diffusion_config.max_timesteps
        )

        # Transformer blocks (mix of standard and efficient blocks)
        self.blocks = nn.ModuleList()
        for i in range(config.n_layers):
            if (config.use_mla or config.use_moe) and i in (config.efficient_layers or []):
                # Use efficient block with MLA/MoE
                efficient_block = EfficientMnemosyneBlock(config.mla_config, config.moe_config)
                self.blocks.append(efficient_block)
            else:
                # Use standard block
                self.blocks.append(MnemosyneBlock(config))

        # Memory layers (Phase 2)
        self.memory_layers = nn.ModuleDict()
        if config.use_memory and config.memory_layers:
            for layer_idx in config.memory_layers:
                if layer_idx < config.n_layers:
                    self.memory_layers[str(layer_idx)] = MnemosyneMemoryLayer(config.memory_config)

        # Output layers
        self.ln_f = nn.LayerNorm(config.d_model, eps=1e-6)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Tie embeddings
        self.lm_head.weight = self.token_embedding.weight

        # Dropout
        self.dropout = nn.Dropout(config.dropout)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights with scaled normal distribution."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_hidden_states: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.

        Args:
            input_ids: Token indices [batch_size, seq_len]
            timesteps: Diffusion timesteps [batch_size]
            attention_mask: Attention mask [batch_size, seq_len]
            use_cache: Whether to return key-value cache
            past_key_values: Cached key-values from previous forward pass
            return_hidden_states: Whether to return all hidden states

        Returns:
            Dictionary with logits and optional hidden states/cache
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Embed tokens
        hidden_states = self.token_embedding(input_ids)

        # Add timestep embedding if in diffusion mode
        if timesteps is not None:
            t_emb = self.timestep_embedding(timesteps)
            # Broadcast timestep embedding to all positions
            t_emb = t_emb.unsqueeze(1).expand(-1, seq_len, -1)
            hidden_states = hidden_states + t_emb

        # Apply dropout
        hidden_states = self.dropout(hidden_states)

        # Prepare attention mask
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, seq_len, device=device)

        # Convert to proper shape for attention
        attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        attention_mask = (1.0 - attention_mask) * -10000.0

        # Storage for outputs
        all_hidden_states = [] if return_hidden_states else None
        present_key_values = [] if use_cache else None

        # Storage for auxiliary losses from MoE blocks
        aux_losses = {}
        moe_load_balancing_losses = []

        # Pass through transformer blocks
        for i, block in enumerate(self.blocks):
            if return_hidden_states:
                all_hidden_states.append(hidden_states)

            past_key_value = past_key_values[i] if past_key_values else None

            # Check if this is an efficient block or standard block
            if isinstance(block, EfficientMnemosyneBlock):
                # Efficient block returns (output, cache, aux_losses)
                hidden_states, present_key_value, block_aux_losses = block(
                    hidden_states,
                    attention_mask=attention_mask,
                    past_kv_latent=past_key_value,
                    use_cache=use_cache,
                )

                # Collect MoE losses
                if "load_balancing_loss" in block_aux_losses:
                    moe_load_balancing_losses.append(block_aux_losses["load_balancing_loss"])

            else:
                # Standard block returns (output, cache)
                hidden_states, present_key_value = block(
                    hidden_states,
                    attention_mask=attention_mask,
                    use_cache=use_cache,
                    past_key_value=past_key_value,
                )

            if use_cache:
                present_key_values.append(present_key_value)

            # Apply memory layer if configured for this layer
            if str(i) in self.memory_layers:
                memory_output = self.memory_layers[str(i)](
                    hidden_states, training=self.training, return_memory_info=False
                )
                hidden_states = memory_output["hidden_states"]

        # Final layer norm
        hidden_states = self.ln_f(hidden_states)

        if return_hidden_states:
            all_hidden_states.append(hidden_states)

        # Get logits
        logits = self.lm_head(hidden_states)

        # Build output dictionary
        outputs = {"logits": logits}

        if return_hidden_states:
            outputs["hidden_states"] = all_hidden_states

        if use_cache:
            outputs["past_key_values"] = present_key_values

        # Add auxiliary losses from MoE blocks
        if moe_load_balancing_losses:
            outputs["moe_load_balancing_loss"] = torch.stack(moe_load_balancing_losses).mean()

        return outputs

    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        max_length: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        do_sample: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        """
        Generate text using the model.

        For Phase 1, this uses standard autoregressive generation.
        In Phase 3, this will be replaced with parallel Mercury generation.
        """
        device = next(self.parameters()).device

        # Initialize with BOS token if no input provided
        if input_ids is None:
            input_ids = torch.tensor([[50256]], device=device)  # GPT-2 style BOS

        batch_size = input_ids.shape[0]
        past_key_values = None

        # Generate tokens one by one
        for _ in range(max_length - input_ids.shape[1]):
            # Forward pass
            outputs = self.forward(
                input_ids=input_ids if past_key_values is None else input_ids[:, -1:],
                use_cache=True,
                past_key_values=past_key_values,
            )

            logits = outputs["logits"][:, -1, :]
            past_key_values = outputs.get("past_key_values")

            # Apply temperature
            if temperature != 1.0:
                logits = logits / temperature

            # Apply top-k filtering
            if top_k is not None:
                indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                logits[indices_to_remove] = -float("inf")

            # Apply top-p (nucleus) filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                # Remove tokens with cumulative probability above threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                indices_to_remove = sorted_indices_to_remove.scatter(
                    -1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = -float("inf")

            # Sample or take argmax
            probs = F.softmax(logits, dim=-1)

            if do_sample:
                next_tokens = torch.multinomial(probs, num_samples=1)
            else:
                next_tokens = torch.argmax(logits, dim=-1, keepdim=True)

            # Append to sequence
            input_ids = torch.cat([input_ids, next_tokens], dim=-1)

            # Stop if all sequences have generated EOS
            if (next_tokens == 50256).all():  # GPT-2 style EOS
                break

        return input_ids


class MnemosyneWithDiffusion(nn.Module):
    """Wrapper that combines Mnemosyne model with discrete diffusion."""

    def __init__(self, config: MnemosyneConfig):
        super().__init__()
        self.config = config

        # Core model
        self.model = MnemosyneModel(config)

        # Diffusion module
        self.diffusion = DiscreteDiffusionBase(config.diffusion_config)

    def forward(
        self,
        input_ids: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with optional diffusion training.

        Args:
            input_ids: Input tokens (or noised tokens if timesteps provided)
            timesteps: Diffusion timesteps (if training with diffusion)
            labels: Target tokens for loss computation

        Returns:
            Dictionary with loss and logits
        """
        # Forward through model
        outputs = self.model(input_ids, timesteps=timesteps, **kwargs)
        logits = outputs["logits"]

        # Compute loss if labels provided
        if labels is not None:
            if timesteps is not None:
                # Diffusion loss - first check if we're dealing with noised input
                # If input_ids are already noised (x_t), use them; otherwise apply noise
                if hasattr(self, "_x_t_cached"):
                    # Use cached x_t from training script
                    x_t = self._x_t_cached
                else:
                    # Apply forward diffusion
                    x_t = self.diffusion.q_sample(labels, timesteps)

                loss_dict = self.diffusion.compute_loss(
                    model_output=logits, x_t=x_t, x_0=labels, t=timesteps
                )
                outputs["loss"] = loss_dict["loss"]
                outputs.update(loss_dict)
            else:
                # Standard language modeling loss
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss_fct = nn.CrossEntropyLoss()
                outputs["loss"] = loss_fct(
                    shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
                )

        return outputs

    @torch.no_grad()
    def sample(
        self,
        num_samples: int = 1,
        seq_length: int = 128,
        temperature: float = 1.0,
        device: Optional[torch.device] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Sample sequences using diffusion.

        Args:
            num_samples: Number of sequences to generate
            seq_length: Length of sequences
            temperature: Sampling temperature
            device: Device to generate on

        Returns:
            Generated token sequences
        """
        if device is None:
            device = next(self.parameters()).device

        # Start from random tokens
        x_T = torch.randint(0, self.config.vocab_size, (num_samples, seq_length), device=device)

        # Denoise step by step
        x_t = x_T
        for t in reversed(range(self.diffusion.config.max_timesteps)):
            t_batch = torch.full((num_samples,), t, device=device)

            # Get model prediction
            outputs = self.model(x_t, timesteps=t_batch)
            logits = outputs["logits"]

            # Apply temperature
            if temperature != 1.0:
                logits = logits / temperature

            # Sample next state
            if t > 0:
                # Use diffusion sampling
                x_t = self.diffusion.p_sample(logits, x_t, t_batch)
            else:
                # Final step - just take argmax or sample
                probs = F.softmax(logits, dim=-1)
                x_t = torch.multinomial(probs.view(-1, self.config.vocab_size), 1)
                x_t = x_t.view(num_samples, seq_length)

        return x_t


# Preset configurations for common use cases
def get_mnemosyne_small() -> MnemosyneConfig:
    """Small model for testing and development."""
    return MnemosyneConfig(
        vocab_size=50257, d_model=512, n_heads=8, n_layers=6, d_ff=2048, max_seq_len=1024
    )


def get_mnemosyne_base() -> MnemosyneConfig:
    """Base model similar to GPT-2 medium."""
    return MnemosyneConfig(
        vocab_size=50257, d_model=768, n_heads=12, n_layers=12, d_ff=3072, max_seq_len=2048
    )


def get_mnemosyne_large() -> MnemosyneConfig:
    """Large model for better performance."""
    return MnemosyneConfig(
        vocab_size=50257, d_model=1024, n_heads=16, n_layers=24, d_ff=4096, max_seq_len=4096
    )


def get_mnemosyne_efficient_small() -> MnemosyneConfig:
    """Small model with efficiency optimizations."""
    return MnemosyneConfig(
        vocab_size=50257,
        d_model=512,
        n_heads=8,
        n_layers=6,
        d_ff=2048,
        max_seq_len=1024,
        use_mla=True,
        use_moe=True,
    )


def get_mnemosyne_efficient_base() -> MnemosyneConfig:
    """Base model with efficiency optimizations."""
    return MnemosyneConfig(
        vocab_size=50257,
        d_model=768,
        n_heads=12,
        n_layers=12,
        d_ff=3072,
        max_seq_len=2048,
        use_mla=True,
        use_moe=True,
    )


def get_mnemosyne_memory_efficient() -> MnemosyneConfig:
    """Model with both memory and efficiency optimizations."""
    return MnemosyneConfig(
        vocab_size=50257,
        d_model=768,
        n_heads=12,
        n_layers=12,
        d_ff=3072,
        max_seq_len=2048,
        use_memory=True,
        use_mla=True,
        use_moe=True,
    )


# Example usage
if __name__ == "__main__":
    # Create small model for testing
    config = get_mnemosyne_small()
    model = MnemosyneWithDiffusion(config)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass
    batch_size = 2
    seq_len = 128
    device = DeviceManager.get_device()

    model = model.to(device)
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    timesteps = torch.randint(
        0, config.diffusion_config.max_timesteps, (batch_size,), device=device
    )

    # Test diffusion forward
    outputs = model(input_ids, timesteps=timesteps, labels=input_ids)
    print(f"Diffusion loss: {outputs['loss'].item():.4f}")

    # Test generation
    generated = model.model.generate(input_ids[:, :10], max_length=50)
    print(f"Generated shape: {generated.shape}")

    # Test diffusion sampling
    samples = model.sample(num_samples=2, seq_length=64)
    print(f"Sampled shape: {samples.shape}")
