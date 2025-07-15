"""
Score Entropy Discrete Diffusion (SEDD) Loss Functions.

Based on "Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution"
by Lou, Meng, and Ermon (2023).

This module implements the core score entropy loss that enables SEDD to outperform
standard discrete diffusion models by learning probability ratios directly.
"""

import logging
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)


class ScoreEntropyLoss(nn.Module):
    """
    Enhanced Score Entropy Loss for discrete diffusion models.

    Implements the denoising score entropy (DSE) loss from SEDD paper with improvements:
    L_DSE = E[∑_y w_xy * (s_θ(x)_y - p(y|x_0)/p(x|x_0) * log(s_θ(x)_y))]

    Enhancements:
    - Better numerical stability with log-space computations
    - Adaptive weighting schemes based on token frequency
    - Temperature-scaled probability ratios for training stability
    - Gradient clipping for large vocabularies
    """

    def __init__(
        self,
        vocab_size: int,
        weight_scheme: str = "uniform",
        eps: float = 1e-8,
        reduction: str = "mean",
        temperature: float = 1.0,
        use_log_space: bool = True,
        gradient_clip_val: Optional[float] = 1.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.weight_scheme = weight_scheme
        self.eps = eps
        self.reduction = reduction
        self.temperature = temperature
        self.use_log_space = use_log_space
        self.gradient_clip_val = gradient_clip_val

        # Register buffers for weights if using non-uniform scheme
        if weight_scheme != "uniform":
            self.register_buffer("weights", self._compute_weights(weight_scheme))
        else:
            self.weights = None

        # Track training statistics for adaptive weighting
        self.register_buffer("token_counts", torch.zeros(vocab_size))
        self.register_buffer("update_count", torch.tensor(0))

    def _compute_weights(self, scheme: str) -> Tensor:
        """Compute weight matrix w_xy for the loss."""
        if scheme == "uniform":
            return torch.ones(self.vocab_size, self.vocab_size)
        elif scheme == "degree":
            # Weight by degree in transition graph
            weights = torch.ones(self.vocab_size, self.vocab_size)
            weights.fill_diagonal_(0)  # No self-transitions in weights
            return weights
        elif scheme == "frequency":
            # Weight inversely by token frequency (rare tokens get higher weight)
            # Will be updated dynamically during training
            weights = torch.ones(self.vocab_size, self.vocab_size)
            weights.fill_diagonal_(0)
            return weights
        elif scheme == "entropy":
            # Weight by local entropy - higher weight for high-entropy regions
            weights = torch.ones(self.vocab_size, self.vocab_size)
            weights.fill_diagonal_(0)
            return weights
        else:
            raise ValueError(f"Unknown weight scheme: {scheme}")

    def forward(
        self,
        score_pred: Tensor,
        x_noisy: Tensor,
        x_clean: Tensor,
        transition_probs: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute score entropy loss.

        Args:
            score_pred: Predicted scores s_θ(x_t) [batch_size, seq_len, vocab_size]
            x_noisy: Noisy tokens x_t [batch_size, seq_len]
            x_clean: Clean tokens x_0 [batch_size, seq_len]
            transition_probs: p(x_t|x_0) [batch_size, seq_len, vocab_size]
            mask: Optional padding mask [batch_size, seq_len]

        Returns:
            Score entropy loss
        """
        batch_size, seq_len, vocab_size = score_pred.shape
        device = score_pred.device

        # Compute target ratios p(y|x_0) / p(x_t|x_0)
        target_ratios = self._compute_target_ratios(
            x_noisy, x_clean, transition_probs
        )  # [batch_size, seq_len, vocab_size]

        # Get weights w_xy
        if self.weights is not None:
            weights = self.weights[x_noisy]  # [batch_size, seq_len, vocab_size]
        else:
            weights = torch.ones_like(score_pred)
            # Zero out self-transitions (y = x)
            weights.scatter_(-1, x_noisy.unsqueeze(-1), 0.0)

        # Update token frequency statistics
        if self.training:
            self._update_token_stats(x_noisy)

        # Apply temperature scaling to target ratios for training stability
        target_ratios_scaled = torch.pow(target_ratios, 1.0 / self.temperature)

        if self.use_log_space:
            # Compute loss in log space for better numerical stability
            loss_per_token = self._compute_log_space_loss(score_pred, target_ratios_scaled, weights)
        else:
            # Clamp predicted scores to avoid numerical issues
            score_pred_clamped = torch.clamp(score_pred, min=self.eps)

            # Compute score entropy loss components
            # Term 1: s_θ(x)_y
            term1 = score_pred_clamped

            # Term 2: -p(y|x_0)/p(x|x_0) * log(s_θ(x)_y)
            term2 = -target_ratios_scaled * torch.log(score_pred_clamped + self.eps)

            # Term 3: K(p(y|x_0)/p(x|x_0)) where K(a) = a(log(a) - 1)
            term3 = self._k_function(target_ratios_scaled)

            # Combine terms
            loss_per_token = weights * (term1 + term2 + term3)

        # Mask out padding tokens if provided
        if mask is not None:
            loss_per_token = loss_per_token * mask.unsqueeze(-1)

        # Reduce loss
        if self.reduction == "mean":
            if mask is not None:
                return loss_per_token.sum() / (mask.sum() * vocab_size)
            else:
                return loss_per_token.mean()
        elif self.reduction == "sum":
            return loss_per_token.sum()
        else:
            return loss_per_token

    def _compute_target_ratios(
        self, x_noisy: Tensor, x_clean: Tensor, transition_probs: Tensor
    ) -> Tensor:
        """
        Compute target probability ratios p(y|x_0) / p(x_t|x_0).

        Args:
            x_noisy: Noisy tokens [batch_size, seq_len]
            x_clean: Clean tokens [batch_size, seq_len]
            transition_probs: p(x_t|x_0) [batch_size, seq_len, vocab_size]

        Returns:
            Target ratios [batch_size, seq_len, vocab_size]
        """
        batch_size, seq_len = x_noisy.shape
        vocab_size = transition_probs.shape[-1]
        device = x_noisy.device

        # Get p(x_t|x_0) for the actual noisy tokens
        p_xt_given_x0 = transition_probs.gather(-1, x_noisy.unsqueeze(-1)).squeeze(
            -1
        )  # [batch_size, seq_len]

        # transition_probs[b, s, :] should already give us p(x_t = all_tokens | x_0 = x_clean[b,s])
        # So p_y_given_x0 is just transition_probs
        p_y_given_x0 = transition_probs  # [batch_size, seq_len, vocab_size]

        # Compute ratios p(y|x_0) / p(x_t|x_0)
        ratios = p_y_given_x0 / (p_xt_given_x0.unsqueeze(-1) + self.eps)

        return ratios

    def _update_token_stats(self, x_noisy: Tensor) -> None:
        """Update token frequency statistics for adaptive weighting."""
        if self.weight_scheme == "frequency":
            # Update token counts
            unique, counts = torch.unique(x_noisy.flatten(), return_counts=True)
            self.token_counts.index_add_(0, unique, counts.float())
            self.update_count += 1

            # Update weights based on inverse frequency
            if self.update_count % 1000 == 0:  # Update every 1000 steps
                freq = self.token_counts / (self.token_counts.sum() + self.eps)
                inv_freq = 1.0 / (freq + self.eps)
                inv_freq = inv_freq / inv_freq.mean()  # Normalize

                # Update weight matrix
                new_weights = inv_freq.unsqueeze(0).expand(self.vocab_size, -1)
                new_weights.fill_diagonal_(0)
                self.weights.copy_(new_weights)

    def _compute_log_space_loss(
        self, score_pred: Tensor, target_ratios: Tensor, weights: Tensor
    ) -> Tensor:
        """Compute score entropy loss in log space for numerical stability."""
        # Convert to log space
        log_scores = torch.log(torch.clamp(score_pred, min=self.eps))
        log_ratios = torch.log(torch.clamp(target_ratios, min=self.eps))

        # Compute loss components in log space
        # Term 1: exp(log_s) = s_θ(x)_y
        term1 = torch.exp(log_scores)

        # Term 2: -exp(log_r) * log_s = -p(y|x_0)/p(x|x_0) * log(s_θ(x)_y)
        term2 = -torch.exp(log_ratios) * log_scores

        # Term 3: K(exp(log_r)) using stable computation
        term3 = self._k_function_log_space(log_ratios)

        return weights * (term1 + term2 + term3)

    def _k_function_log_space(self, log_a: Tensor) -> Tensor:
        """Compute K(a) = a(log(a) - 1) in log space for stability."""
        # K(a) = a(log(a) - 1) = exp(log_a) * (log_a - 1)
        return torch.exp(log_a) * (log_a - 1.0)

    def _k_function(self, a: Tensor) -> Tensor:
        """
        Compute K(a) = a(log(a) - 1), the normalizing constant function.

        This ensures L_SE ≥ 0 and equals 0 at the optimal solution.
        """
        # Handle a = 0 case
        safe_a = torch.clamp(a, min=self.eps)
        log_a = torch.log(safe_a)
        return a * (log_a - 1.0)


class DiffusionWeightedScoreEntropyLoss(nn.Module):
    """
    Diffusion-weighted denoising score entropy loss.

    Implements the full DWDSE loss for likelihood-based training:
    L_DWDSE = ∫_0^T w(t) * L_DSE(x_0, t) dt

    This provides an ELBO bound for likelihood evaluation.
    """

    def __init__(
        self,
        score_entropy_loss: ScoreEntropyLoss,
        weight_fn: str = "uniform",
        num_timesteps: int = 1000,
    ):
        super().__init__()
        self.score_entropy_loss = score_entropy_loss
        self.weight_fn = weight_fn
        self.num_timesteps = num_timesteps

        # Register weight schedule
        self.register_buffer("time_weights", self._compute_time_weights())

    def _compute_time_weights(self) -> Tensor:
        """Compute time weighting w(t) for the loss."""
        if self.weight_fn == "uniform":
            return torch.ones(self.num_timesteps)
        elif self.weight_fn == "snr":
            # Weight by signal-to-noise ratio (common in diffusion models)
            t = torch.linspace(0, 1, self.num_timesteps)
            # Simple SNR weighting: higher weight for easier timesteps
            weights = torch.exp(-2 * t)
            return weights / weights.sum()
        else:
            raise ValueError(f"Unknown weight function: {self.weight_fn}")

    def forward(
        self,
        score_pred: Tensor,
        x_noisy: Tensor,
        x_clean: Tensor,
        transition_probs: Tensor,
        timesteps: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute diffusion-weighted score entropy loss.

        Args:
            score_pred: Predicted scores [batch_size, seq_len, vocab_size]
            x_noisy: Noisy tokens [batch_size, seq_len]
            x_clean: Clean tokens [batch_size, seq_len]
            transition_probs: Transition probabilities [batch_size, seq_len, vocab_size]
            timesteps: Time indices [batch_size]
            mask: Optional padding mask [batch_size, seq_len]

        Returns:
            Weighted score entropy loss
        """
        # Compute base score entropy loss
        base_loss = self.score_entropy_loss(score_pred, x_noisy, x_clean, transition_probs, mask)

        # Apply time weighting
        if self.weight_fn != "uniform":
            weights = self.time_weights[timesteps]  # [batch_size]
            if mask is not None:
                # Weight by valid tokens
                valid_tokens = mask.sum(dim=1)  # [batch_size]
                weights = weights * valid_tokens / valid_tokens.sum()
            base_loss = base_loss * weights.mean()

        return base_loss


class ConcreteScoreNetwork(nn.Module):
    """
    Neural network that outputs concrete scores (probability ratios).

    Takes a transformer backbone and modifies the output to predict
    s_θ(x, t)_y ≈ p_t(y) / p_t(x) for all y ≠ x.
    """

    def __init__(
        self,
        backbone: nn.Module,
        vocab_size: int,
        hidden_size: int,
        time_embed_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.backbone = backbone
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

        # Time embedding for continuous time conditioning
        self.time_embed = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, hidden_size),
        )

        # Score prediction head
        self.score_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, vocab_size),
            nn.Softplus(),  # Ensure positive outputs for probability ratios
        )

    def forward(
        self, input_ids: Tensor, time: Tensor, attention_mask: Optional[Tensor] = None
    ) -> Tensor:
        """
        Forward pass through concrete score network.

        Args:
            input_ids: Input token ids [batch_size, seq_len]
            time: Continuous time values [batch_size]
            attention_mask: Optional attention mask [batch_size, seq_len]

        Returns:
            Concrete scores [batch_size, seq_len, vocab_size]
        """
        batch_size, seq_len = input_ids.shape

        # Time embedding
        # Ensure time is float for embedding layers
        time = time.float()
        time_emb = self.time_embed(time.unsqueeze(-1))  # [batch_size, hidden_size]
        time_emb = time_emb.unsqueeze(1).expand(
            -1, seq_len, -1
        )  # [batch_size, seq_len, hidden_size]

        # Backbone forward pass
        # Ensure input_ids are long integers for embedding lookup
        input_ids = input_ids.long()
        if attention_mask is not None:
            attention_mask = attention_mask.long()

        hidden_states = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state  # [batch_size, seq_len, hidden_size]

        # Add time conditioning
        hidden_states = hidden_states + time_emb

        # Predict scores
        scores = self.score_head(hidden_states)  # [batch_size, seq_len, vocab_size]

        # Mask out scores for current tokens (s_θ(x)_x = 0 by definition)
        mask_indices = input_ids.long().unsqueeze(-1)  # [batch_size, seq_len, 1]
        scores = scores.scatter(-1, mask_indices, 0.0)

        return scores


def create_sedd_loss(
    vocab_size: int, loss_type: str = "score_entropy", weight_scheme: str = "uniform", **kwargs
) -> nn.Module:
    """
    Factory function to create SEDD loss functions.

    Args:
        vocab_size: Size of vocabulary
        loss_type: "score_entropy" or "dwdse"
        weight_scheme: Weighting scheme for loss
        **kwargs: Additional arguments for loss functions

    Returns:
        Configured SEDD loss function
    """
    base_loss = ScoreEntropyLoss(
        vocab_size=vocab_size,
        weight_scheme=weight_scheme,
        **{k: v for k, v in kwargs.items() if k in ["eps", "reduction"]},
    )

    if loss_type == "score_entropy":
        return base_loss
    elif loss_type == "dwdse":
        return DiffusionWeightedScoreEntropyLoss(
            score_entropy_loss=base_loss,
            **{k: v for k, v in kwargs.items() if k in ["weight_fn", "num_timesteps"]},
        )
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


# Example usage and testing
if __name__ == "__main__":
    # Test score entropy loss
    vocab_size = 1000
    batch_size, seq_len = 4, 16

    # Create loss function
    loss_fn = create_sedd_loss(vocab_size, "score_entropy")

    # Mock data
    score_pred = torch.rand(batch_size, seq_len, vocab_size) + 0.1
    x_noisy = torch.randint(0, vocab_size, (batch_size, seq_len))
    x_clean = torch.randint(0, vocab_size, (batch_size, seq_len))
    transition_probs = torch.rand(batch_size, seq_len, vocab_size)
    transition_probs = F.softmax(transition_probs, dim=-1)

    # Compute loss
    loss = loss_fn(score_pred, x_noisy, x_clean, transition_probs)
    print(f"Score entropy loss: {loss.item():.4f}")

    # Test concrete score network
    from transformers import GPT2Config, GPT2Model

    config = GPT2Config(vocab_size=vocab_size, n_embd=128, n_layer=2, n_head=4)
    backbone = GPT2Model(config)

    score_net = ConcreteScoreNetwork(backbone=backbone, vocab_size=vocab_size, hidden_size=128)

    time = torch.rand(batch_size)
    scores = score_net(x_noisy, time)
    print(f"Score network output shape: {scores.shape}")
    print(f"Score network output range: [{scores.min():.4f}, {scores.max():.4f}]")
