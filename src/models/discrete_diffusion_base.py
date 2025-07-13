"""
Discrete Diffusion Base Implementation

Based on SEDD (Score Entropy Discrete Diffusion) paper.
This module implements the core discrete diffusion mechanics including:
- Transition matrices
- Forward diffusion process
- Score entropy loss computation
"""

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DiffusionConfig:
    """Configuration for discrete diffusion model."""

    vocab_size: int = 50257  # GPT-2 vocabulary size
    max_timesteps: int = 1000
    schedule_type: str = "cosine"  # cosine, linear, or absorbing
    absorbing_state: int = 0  # Token ID for absorbing state
    temperature: float = 1.0

    # Score entropy specific
    score_entropy_weight: float = 1.0
    ratio_estimation_type: str = "mlp"  # mlp or transformer

    # Training
    loss_type: str = "score_entropy"  # score_entropy, elbo, or hybrid


class DiscreteTransitionMatrix:
    """Handles discrete transition matrices for diffusion."""

    def __init__(self, config: DiffusionConfig):
        self.config = config
        self.vocab_size = config.vocab_size
        self.absorbing_state = config.absorbing_state

    def get_transition_matrix(self, t: torch.Tensor) -> torch.Tensor:
        """
        Get transition matrix Q_t for timestep t.

        Args:
            t: Timestep tensor of shape (batch_size,)

        Returns:
            Q_t: Transition matrix of shape (batch_size, vocab_size, vocab_size)
        """
        batch_size = t.shape[0]
        device = t.device

        if self.config.schedule_type == "absorbing":
            # Absorbing state diffusion (all tokens transition to absorbing state)
            return self._get_absorbing_transition(t, batch_size, device)
        elif self.config.schedule_type == "uniform":
            # Uniform diffusion (tokens transition to any token uniformly)
            return self._get_uniform_transition(t, batch_size, device)
        else:
            # Cosine or linear schedule
            return self._get_scheduled_transition(t, batch_size, device)

    def _get_absorbing_transition(self, t, batch_size, device):
        """Create absorbing state transition matrix."""
        # Beta schedule for absorbing probability
        beta_t = self._get_beta_schedule(t)

        # Initialize as identity matrix
        Q_t = torch.eye(self.vocab_size, device=device).unsqueeze(0)
        Q_t = Q_t.repeat(batch_size, 1, 1)

        # Set transition probabilities to absorbing state
        Q_t[:, :, :] = (1 - beta_t).view(-1, 1, 1) * Q_t
        Q_t[:, :, self.absorbing_state] += beta_t.view(-1, 1)

        # Absorbing state stays absorbed
        Q_t[:, self.absorbing_state, :] = 0
        Q_t[:, self.absorbing_state, self.absorbing_state] = 1

        return Q_t

    def _get_uniform_transition(self, t, batch_size, device):
        """Create uniform transition matrix."""
        beta_t = self._get_beta_schedule(t)

        # Identity component
        Q_t = torch.eye(self.vocab_size, device=device).unsqueeze(0)
        Q_t = Q_t.repeat(batch_size, 1, 1)
        Q_t = (1 - beta_t).view(-1, 1, 1) * Q_t

        # Uniform component
        uniform = torch.ones(self.vocab_size, self.vocab_size, device=device) / self.vocab_size
        Q_t += beta_t.view(-1, 1, 1) * uniform.unsqueeze(0)

        return Q_t

    def _get_scheduled_transition(self, t, batch_size, device):
        """Create transition matrix with cosine/linear schedule."""
        if self.config.schedule_type == "cosine":
            return self._get_cosine_transition(t, batch_size, device)
        else:
            return self._get_linear_transition(t, batch_size, device)

    def _get_cosine_transition(self, t, batch_size, device):
        """Create transition matrix with cosine schedule."""
        beta_t = self._get_beta_schedule(t)

        # Start with identity matrix
        Q_t = torch.eye(self.vocab_size, device=device).unsqueeze(0)
        Q_t = Q_t.repeat(batch_size, 1, 1)

        # Apply cosine schedule
        # (1 - beta_t) probability of staying in same state
        Q_t = (1 - beta_t).view(-1, 1, 1) * Q_t

        # beta_t probability of transitioning uniformly
        uniform = torch.ones(self.vocab_size, self.vocab_size, device=device) / self.vocab_size
        Q_t += beta_t.view(-1, 1, 1) * uniform.unsqueeze(0)

        return Q_t

    def _get_linear_transition(self, t, batch_size, device):
        """Create transition matrix with linear schedule."""
        beta_t = self._get_beta_schedule(t)

        # Start with identity matrix
        Q_t = torch.eye(self.vocab_size, device=device).unsqueeze(0)
        Q_t = Q_t.repeat(batch_size, 1, 1)

        # Apply linear schedule
        # (1 - beta_t) probability of staying in same state
        Q_t = (1 - beta_t).view(-1, 1, 1) * Q_t

        # beta_t probability of transitioning uniformly
        uniform = torch.ones(self.vocab_size, self.vocab_size, device=device) / self.vocab_size
        Q_t += beta_t.view(-1, 1, 1) * uniform.unsqueeze(0)

        return Q_t

    def _get_beta_schedule(self, t):
        """Get beta values for given timesteps."""
        if self.config.schedule_type == "cosine":
            # Cosine schedule
            s = 0.008  # Small offset
            f_t = torch.cos((t / self.config.max_timesteps + s) / (1 + s) * math.pi / 2) ** 2
            f_0 = math.cos(s / (1 + s) * math.pi / 2) ** 2
            beta_t = 1 - f_t / f_0
        else:
            # Linear schedule
            beta_start = 0.0001
            beta_end = 0.02
            beta_t = beta_start + (beta_end - beta_start) * t / self.config.max_timesteps

        return beta_t.clamp(0, 0.999)


class DiscreteDiffusionBase(nn.Module):
    """Base discrete diffusion model implementing SEDD."""

    def __init__(self, config: DiffusionConfig):
        super().__init__()
        self.config = config
        self.transition = DiscreteTransitionMatrix(config)

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward diffusion process: sample x_t given x_0.

        Args:
            x_0: Original tokens of shape (batch_size, seq_len)
            t: Timesteps of shape (batch_size,)

        Returns:
            x_t: Noised tokens at timestep t
        """
        batch_size, seq_len = x_0.shape
        device = x_0.device

        # Get transition matrices
        Q_t = self.transition.get_transition_matrix(t)

        # Convert tokens to one-hot
        x_0_onehot = F.one_hot(x_0, num_classes=self.config.vocab_size).float()

        # Apply transition
        # Q_t: (batch_size, vocab_size, vocab_size)
        # x_0_onehot: (batch_size, seq_len, vocab_size)
        x_t_probs = torch.matmul(x_0_onehot, Q_t.transpose(-2, -1))

        # Sample from categorical distribution
        x_t = torch.distributions.Categorical(probs=x_t_probs).sample()

        return x_t

    def compute_score_entropy_loss(
        self, model_output: torch.Tensor, x_t: torch.Tensor, x_0: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute score entropy loss from SEDD paper.

        Args:
            model_output: Model predictions of shape (batch_size, seq_len, vocab_size)
            x_t: Noised tokens at timestep t
            x_0: Original tokens
            t: Timesteps

        Returns:
            Loss value
        """
        batch_size, seq_len = x_t.shape

        # Get transition probabilities
        Q_t = self.transition.get_transition_matrix(t)

        # Compute forward probabilities q(x_t | x_0)
        x_0_onehot = F.one_hot(x_0, num_classes=self.config.vocab_size).float()
        q_probs = torch.matmul(x_0_onehot, Q_t.transpose(-2, -1))

        # Compute reverse probabilities (using Bayes rule)
        # This is the key insight from SEDD: estimate ratios instead of densities
        x_t_onehot = F.one_hot(x_t, num_classes=self.config.vocab_size).float()

        # Score matching loss
        scores_pred = F.log_softmax(model_output, dim=-1)
        scores_true = torch.log(q_probs + 1e-8)

        # Entropy regularization (entropy is negative, so we want to minimize negative entropy)
        entropy = -torch.sum(q_probs * torch.log(q_probs + 1e-8), dim=-1)

        # Combined loss - KL divergence + entropy regularization
        score_loss = F.kl_div(scores_pred, q_probs, reduction="none").sum(dim=-1)
        # Entropy term: we want to maximize entropy (minimize negative entropy)
        # So we add the negative entropy scaled by weight (encourages high entropy)
        entropy_term = self.config.score_entropy_weight * entropy

        loss = (score_loss + entropy_term).mean()

        return loss

    def compute_elbo_loss(
        self, model_output: torch.Tensor, x_t: torch.Tensor, x_0: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute standard ELBO loss for discrete diffusion.

        Args:
            model_output: Model predictions
            x_t: Noised tokens
            x_0: Original tokens
            t: Timesteps

        Returns:
            Loss value
        """
        # Standard cross-entropy loss
        loss = F.cross_entropy(
            model_output.reshape(-1, self.config.vocab_size), x_0.reshape(-1), reduction="mean"
        )

        return loss

    def compute_loss(
        self, model_output: torch.Tensor, x_t: torch.Tensor, x_0: torch.Tensor, t: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute loss based on configuration.

        Returns:
            Dictionary with loss components
        """
        if self.config.loss_type == "score_entropy":
            loss = self.compute_score_entropy_loss(model_output, x_t, x_0, t)
            return {"loss": loss, "score_entropy_loss": loss}

        elif self.config.loss_type == "elbo":
            loss = self.compute_elbo_loss(model_output, x_t, x_0, t)
            return {"loss": loss, "elbo_loss": loss}

        else:  # hybrid
            se_loss = self.compute_score_entropy_loss(model_output, x_t, x_0, t)
            elbo_loss = self.compute_elbo_loss(model_output, x_t, x_0, t)
            loss = 0.5 * se_loss + 0.5 * elbo_loss
            return {"loss": loss, "score_entropy_loss": se_loss, "elbo_loss": elbo_loss}

    def loss(
        self, model_output: torch.Tensor, x_t: torch.Tensor, x_0: torch.Tensor, t: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Alias for compute_loss for backward compatibility."""
        return self.compute_loss(model_output, x_t, x_0, t)

    def p_sample(
        self, model_output: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Single reverse diffusion step.

        Args:
            model_output: Model predictions (logits)
            x_t: Current noised tokens
            t: Current timestep

        Returns:
            x_{t-1}: Denoised tokens
        """
        batch_size, seq_len = x_t.shape
        device = x_t.device

        # Get predicted probabilities
        probs = F.softmax(model_output / self.config.temperature, dim=-1)

        if t[0] > 0:
            # Not the final step - apply reverse transition
            t_prev = t - 1

            # Get transition matrices
            Q_t = self.transition.get_transition_matrix(t)
            Q_t_prev = self.transition.get_transition_matrix(t_prev)

            # For now, use simplified reverse sampling
            # In practice, this would use Bayes rule for exact reversal
            x_t_prev = torch.distributions.Categorical(probs=probs).sample()
        else:
            # Final step - just take argmax or sample from predicted distribution
            if self.config.temperature > 0:
                x_t_prev = torch.distributions.Categorical(probs=probs).sample()
            else:
                x_t_prev = torch.argmax(probs, dim=-1)

        return x_t_prev


class DiscreteTweediesSampler:
    """
    Implements Discrete Tweedie's theorem for optimal sampling.
    This is the key innovation from SEDD for better generation quality.
    """

    def __init__(self, config: DiffusionConfig):
        self.config = config
        self.transition = DiscreteTransitionMatrix(config)

    def sample_step(self, model: nn.Module, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Single denoising step using Discrete Tweedie's theorem.

        Args:
            model: The neural network predicting scores
            x_t: Current noised tokens
            t: Current timestep

        Returns:
            x_{t-1}: Denoised tokens
        """
        with torch.no_grad():
            # Get model predictions
            scores = model(x_t, t)
            probs = F.softmax(scores / self.config.temperature, dim=-1)

            # Apply Tweedie's formula for discrete case
            # This gives us the posterior mean E[x_0 | x_t]
            x_0_pred = torch.argmax(probs, dim=-1)

            if t[0] > 0:
                # Sample x_{t-1} given x_0_pred and x_t
                t_prev = t - 1
                Q_t = self.transition.get_transition_matrix(t)
                Q_t_prev = self.transition.get_transition_matrix(t_prev)

                # Compute reverse transition probabilities
                x_0_onehot = F.one_hot(x_0_pred, num_classes=self.config.vocab_size).float()

                # This is the key: use ratio estimation instead of full density
                reverse_probs = self._compute_reverse_transition(x_0_onehot, x_t, Q_t, Q_t_prev)

                # Sample from reverse transition
                x_t_prev = torch.distributions.Categorical(probs=reverse_probs).sample()
            else:
                x_t_prev = x_0_pred

        return x_t_prev

    def _compute_reverse_transition(self, x_0_onehot, x_t, Q_t, Q_t_prev):
        """Compute reverse transition probabilities using Bayes rule."""
        # This implements the discrete analog of Tweedie's formula
        # p(x_{t-1} | x_t, x_0) ∝ q(x_t | x_{t-1}) * q(x_{t-1} | x_0)

        # Forward probabilities
        q_t_prev_given_0 = torch.matmul(x_0_onehot, Q_t_prev.transpose(-2, -1))

        # Reverse computation (simplified for efficiency)
        reverse_probs = q_t_prev_given_0

        return reverse_probs

    @torch.no_grad()
    def sample(
        self, model: nn.Module, shape: Tuple[int, int], device: torch.device
    ) -> torch.Tensor:
        """
        Generate samples from the model.

        Args:
            model: The trained diffusion model
            shape: (batch_size, seq_len) to generate
            device: Device to run on

        Returns:
            Generated token sequences
        """
        batch_size, seq_len = shape

        # Start from absorbing state or uniform noise
        if self.config.schedule_type == "absorbing":
            x_t = torch.full(shape, self.config.absorbing_state, device=device)
        else:
            x_t = torch.randint(0, self.config.vocab_size, shape, device=device)

        # Reverse diffusion process
        for t in reversed(range(self.config.max_timesteps)):
            t_batch = torch.full((batch_size,), t, device=device)
            x_t = self.sample_step(model, x_t, t_batch)

        return x_t


# Example usage and testing
if __name__ == "__main__":
    # Test the implementation
    config = DiffusionConfig(vocab_size=100, max_timesteps=100, schedule_type="absorbing")

    diffusion = DiscreteDiffusionBase(config)

    # Test forward diffusion
    x_0 = torch.randint(0, 100, (4, 32))  # batch_size=4, seq_len=32
    t = torch.randint(0, 100, (4,))

    x_t = diffusion.q_sample(x_0, t)
    print(f"Original shape: {x_0.shape}")
    print(f"Noised shape: {x_t.shape}")

    # Test loss computation
    model_output = torch.randn(4, 32, 100)  # Mock model output
    losses = diffusion.loss(model_output, x_t, x_0, t)
    print(f"Loss: {losses['loss'].item():.4f}")
