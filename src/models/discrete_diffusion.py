"""
Discrete diffusion transition matrices for Mercury-SEDD implementation.

Based on "Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution"
by Lou, Meng, and Ermon (2023).

This module implements the core discrete diffusion process using transition matrices
Q_uniform and Q_absorb, with efficient computation of matrix exponentials.
"""

import logging
import math
from abc import ABC, abstractmethod
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..utils import DeviceManager

logger = logging.getLogger(__name__)


class DiscreteTransitionMatrix(ABC, nn.Module):
    """
    Abstract base class for discrete diffusion transition matrices.

    Following the SEDD formulation:
    dp_t/dt = Q_t p_t, where Q_t are transition matrices with:
    - Non-negative off-diagonal entries
    - Columns that sum to zero
    - Q_t = σ(t)Q for simple scalar scheduling
    """

    def __init__(self, vocab_size: int, device: Optional[torch.device] = None):
        super().__init__()
        self.vocab_size = vocab_size
        self.device = device or torch.device("cpu")

        # Register the base transition matrix Q
        self.register_buffer("Q", self._build_transition_matrix())

    @abstractmethod
    def _build_transition_matrix(self) -> Tensor:
        """
        Build the base transition matrix Q.

        Returns:
            Q: Transition matrix of shape [vocab_size, vocab_size]
        """
        pass

    def forward(self, t: Tensor, x: Optional[Tensor] = None) -> Tensor:
        """
        Compute the transition probabilities exp(σ(t)Q).

        Args:
            t: Time tensor of shape [batch_size] or scalar
            x: Optional token tensor [batch_size, seq_len] (unused in base implementation)

        Returns:
            Transition probabilities of shape [batch_size, vocab_size, vocab_size] or [vocab_size, vocab_size]
        """
        # Get rate parameter σ(t)
        rate = self.get_rate_parameter(t)

        # Compute exp(σ(t)Q) efficiently
        return self.matrix_exponential(rate)

    def get_rate_parameter(self, t: Tensor) -> Tensor:
        """
        Get the rate parameter σ(t) for time t.

        Args:
            t: Time tensor in [0, 1]

        Returns:
            Rate parameter σ(t)
        """
        # Linear schedule: σ(t) = β₁ + t(β_T - β₁)
        # For simplicity, use σ(t) = t for now
        return t

    @abstractmethod
    def matrix_exponential(self, rate: Tensor) -> Tensor:
        """
        Compute exp(rate * Q) efficiently.

        Args:
            rate: Rate parameter tensor

        Returns:
            Matrix exponential exp(rate * Q)
        """
        pass

    def get_stationary_distribution(self) -> Tensor:
        """
        Get the stationary distribution π where πQ = 0.

        Returns:
            Stationary distribution of shape [vocab_size]
        """
        # For most cases, uniform distribution is a good approximation
        return torch.ones(self.vocab_size, device=self.device) / self.vocab_size

    def validate_matrix_properties(self) -> bool:
        """
        Validate that Q has the required properties for a transition matrix.

        Returns:
            True if valid, raises ValueError otherwise
        """
        Q = self.Q

        # Check non-negative off-diagonal entries
        off_diag_mask = ~torch.eye(self.vocab_size, dtype=torch.bool, device=self.device)
        if (Q[off_diag_mask] < 0).any():
            raise ValueError("Q must have non-negative off-diagonal entries")

        # Check columns sum to zero (allowing small numerical errors)
        col_sums = Q.sum(dim=0)
        if not torch.allclose(col_sums, torch.zeros_like(col_sums), atol=1e-6):
            raise ValueError(f"Q columns must sum to zero, got sums: {col_sums}")

        logger.debug("Transition matrix properties validated successfully")
        return True


class UniformTransitionMatrix(DiscreteTransitionMatrix):
    """
    Uniform transition matrix Q_uniform.

    Transitions uniformly to all other tokens with equal probability.
    Q_uniform[i,j] = 1/(vocab_size-1) for i≠j, Q_uniform[i,i] = -1
    """

    def _build_transition_matrix(self) -> Tensor:
        """Build uniform transition matrix."""
        Q = torch.ones(self.vocab_size, self.vocab_size, device=self.device)
        Q = Q / (self.vocab_size - 1)  # Normalize off-diagonal entries

        # Set diagonal to make columns sum to zero
        Q.fill_diagonal_(-1.0)

        logger.debug(f"Built uniform transition matrix of size {self.vocab_size}x{self.vocab_size}")
        return Q

    def matrix_exponential(self, rate: Tensor) -> Tensor:
        """
        Efficient computation of exp(rate * Q_uniform).

        For uniform transitions, we can use the closed-form solution:
        exp(rate * Q_uniform) = (1/N) * (1 + (N-1) * exp(-rate)) * I +
                                (1/N) * (1 - exp(-rate)) * (1 - I)

        Where N = vocab_size, I = identity matrix
        """
        # Handle batched rate
        if rate.dim() > 0:
            batch_size = rate.shape[0]
            # Expand to [batch_size, vocab_size, vocab_size]
            rate = rate.view(-1, 1, 1)
        else:
            batch_size = None

        N = self.vocab_size

        # Compute exp(-rate)
        exp_neg_rate = torch.exp(-rate)

        # Diagonal term: (1/N) * (1 + (N-1) * exp(-rate))
        diag_term = (1 + (N - 1) * exp_neg_rate) / N

        # Off-diagonal term: (1/N) * (1 - exp(-rate))
        off_diag_term = (1 - exp_neg_rate) / N

        # Build matrix
        if batch_size is not None:
            # Batched case
            result = off_diag_term.expand(batch_size, N, N).clone()
            # Set diagonal
            diag_indices = torch.arange(N, device=self.device)
            for i in range(batch_size):
                result[i, diag_indices, diag_indices] = diag_term[i].squeeze()
        else:
            # Single matrix case
            result = torch.full((N, N), off_diag_term.item(), device=self.device)
            result.fill_diagonal_(diag_term.item())

        return result

    def get_stationary_distribution(self) -> Tensor:
        """Uniform distribution is the stationary distribution."""
        return torch.ones(self.vocab_size, device=self.device) / self.vocab_size

    def add_noise(self, x_clean: Tensor, t: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Add noise to clean data x_clean at timestep t.

        Args:
            x_clean: Clean token indices [batch_size, seq_len]
            t: Timestep values in [0, 1] [batch_size]

        Returns:
            x_noisy: Noisy token indices [batch_size, seq_len]
            x_clean: Original clean tokens (unchanged)
        """
        batch_size, seq_len = x_clean.shape

        # Get transition probabilities for each timestep
        transition_probs = self.forward(t)  # [batch_size, vocab_size, vocab_size]

        # Sample noisy tokens
        x_noisy = torch.zeros_like(x_clean)

        for b in range(batch_size):
            for s in range(seq_len):
                # Get distribution over new tokens given original token
                clean_token = x_clean[b, s]
                probs = transition_probs[b, :, clean_token]  # [vocab_size]

                # Sample new token
                x_noisy[b, s] = torch.multinomial(probs, 1).item()

        return x_noisy, x_clean

    def get_transition_probs(self, x_clean: Tensor, x_noisy: Tensor, t: Tensor) -> Tensor:
        """
        Get transition probabilities from x_clean to x_noisy at timestep t.

        Args:
            x_clean: Clean token indices [batch_size, seq_len]
            x_noisy: Noisy token indices [batch_size, seq_len]
            t: Timestep values in [0, 1] [batch_size]

        Returns:
            Transition probabilities [batch_size, seq_len]
        """
        batch_size, seq_len = x_clean.shape

        # Get full transition matrix
        transition_matrix = self.forward(t)  # [batch_size, vocab_size, vocab_size]

        # Extract specific transition probabilities
        probs = torch.zeros(batch_size, seq_len, device=self.device)

        for b in range(batch_size):
            for s in range(seq_len):
                probs[b, s] = transition_matrix[b, x_noisy[b, s], x_clean[b, s]]

        return probs


class AbsorbingTransitionMatrix(DiscreteTransitionMatrix):
    """
    Absorbing transition matrix Q_absorb.

    Uses a special [MASK] token that absorbs all probability mass.
    All tokens transition to the mask token with rate 1.
    Q_absorb[mask, j] = 1 for j ≠ mask, Q_absorb[j, j] = -1 for j ≠ mask
    """

    def __init__(self, vocab_size: int, mask_token_id: int, device: Optional[torch.device] = None):
        self.mask_token_id = mask_token_id
        if mask_token_id >= vocab_size or mask_token_id < 0:
            raise ValueError(f"mask_token_id {mask_token_id} must be in [0, {vocab_size})")

        super().__init__(vocab_size, device)

    def _build_transition_matrix(self) -> Tensor:
        """Build absorbing transition matrix."""
        Q = torch.zeros(self.vocab_size, self.vocab_size, device=self.device)

        # All non-mask tokens transition to mask token
        mask_idx = self.mask_token_id
        for j in range(self.vocab_size):
            if j != mask_idx:
                Q[mask_idx, j] = 1.0  # Transition to mask
                Q[j, j] = -1.0  # Exit current state

        # Mask token stays in mask (diagonal = 0 for mask token)
        Q[mask_idx, mask_idx] = 0.0

        logger.debug(f"Built absorbing transition matrix with mask_token_id={mask_idx}")
        return Q

    def matrix_exponential(self, rate: Tensor) -> Tensor:
        """
        Efficient computation of exp(rate * Q_absorb).

        For absorbing transitions, the matrix exponential exp(tQ) represents:
        - exp(tQ)[i,j] = probability of being in state i at time t, starting from state j

        For the absorbing matrix:
        - From non-mask state j: probability exp(-t) stays in j, probability (1-exp(-t)) goes to mask
        - From mask state: probability 1 stays in mask, probability 0 goes anywhere else
        """
        # Handle batched rate
        if rate.dim() > 0:
            batch_size = rate.shape[0]
            rate = rate.view(-1, 1, 1)
        else:
            batch_size = None

        N = self.vocab_size
        mask_idx = self.mask_token_id

        # Compute exp(-rate)
        exp_neg_rate = torch.exp(-rate)

        if batch_size is not None:
            # Batched case
            result = torch.zeros(batch_size, N, N, device=self.device)

            # For each starting state (column j)
            for j in range(N):
                if j != mask_idx:
                    # Starting from non-mask state j
                    result[:, j, j] = exp_neg_rate.squeeze(-1).squeeze(-1)  # Stay in j
                    result[:, mask_idx, j] = 1 - exp_neg_rate.squeeze(-1).squeeze(-1)  # Go to mask
                else:
                    # Starting from mask state
                    result[:, mask_idx, j] = 1.0  # Stay in mask

        else:
            # Single matrix case
            result = torch.zeros(N, N, device=self.device)

            exp_val = exp_neg_rate.item()
            transition_prob = 1 - exp_val

            # For each starting state (column j)
            for j in range(N):
                if j != mask_idx:
                    # Starting from non-mask state j
                    result[j, j] = exp_val  # Stay in j
                    result[mask_idx, j] = transition_prob  # Go to mask
                else:
                    # Starting from mask state
                    result[mask_idx, j] = 1.0  # Stay in mask

        return result

    def get_stationary_distribution(self) -> Tensor:
        """Absorbing state concentrates all mass on mask token."""
        dist = torch.zeros(self.vocab_size, device=self.device)
        dist[self.mask_token_id] = 1.0
        return dist


class DiscreteForwardProcess(nn.Module):
    """
    Forward diffusion process for discrete data.

    Implements the forward SDE: dp_t/dt = Q_t p_t
    with transition matrix Q_t = σ(t) * Q
    """

    def __init__(
        self,
        transition_matrix: DiscreteTransitionMatrix,
        schedule_type: str = "linear",
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        num_timesteps: int = 1000,
    ):
        super().__init__()
        self.transition_matrix = transition_matrix
        self.schedule_type = schedule_type
        self.num_timesteps = num_timesteps

        # Create noise schedule
        if schedule_type == "linear":
            betas = torch.linspace(beta_start, beta_end, num_timesteps)
        elif schedule_type == "cosine":
            # Cosine schedule from Nichol & Dhariwal
            s = 0.008
            steps = torch.arange(num_timesteps + 1, dtype=torch.float32) / num_timesteps
            alphas_cumprod = torch.cos((steps + s) / (1 + s) * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            betas = torch.clamp(betas, 0, 0.999)
        elif schedule_type == "exponential":
            # Exponential schedule: beta(t) = beta_start * exp(t * log(beta_end/beta_start))
            t = torch.linspace(0, 1, num_timesteps)
            betas = beta_start * torch.exp(t * math.log(beta_end / beta_start))
            betas = torch.clamp(betas, 0, 0.999)
        elif schedule_type == "adaptive":
            # Adaptive schedule: starts slow, accelerates in middle, slows at end
            # This is a custom schedule that adapts to the diffusion process
            t = torch.linspace(0, 1, num_timesteps)
            # Use a sigmoid-like function for smooth acceleration/deceleration
            scale = 10.0  # Controls steepness of the transition
            mid_point = 0.5  # Where the acceleration peaks
            weight = (
                torch.sigmoid(scale * (t - mid_point))
                * torch.sigmoid(scale * (mid_point - t))
                * 4.0
            )
            weight = weight / weight.max()  # Normalize to [0, 1]
            # Interpolate between beta_start and beta_end with the weight
            betas = beta_start + (beta_end - beta_start) * weight
            betas = torch.clamp(betas, beta_start, beta_end)
        else:
            raise ValueError(f"Unknown schedule type: {schedule_type}")

        self.register_buffer("betas", betas)

        # Compute cumulative products
        alphas = 1 - betas
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", torch.cumprod(alphas, dim=0))

        # For efficient sampling
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(self.alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1 - self.alphas_cumprod))

    def q_sample(self, x_start: Tensor, t: Tensor) -> Tensor:
        """
        Sample from q(x_t | x_0) - the forward process at time t.

        Args:
            x_start: Clean data [batch_size, seq_len]
            t: Time indices [batch_size]

        Returns:
            Noisy samples x_t [batch_size, seq_len]
        """
        batch_size, seq_len = x_start.shape

        # Convert discrete timesteps to continuous time in [0, 1]
        continuous_t = t.float() / self.num_timesteps

        # Get transition probabilities exp(σ(t)Q)
        transition_probs = self.transition_matrix(
            continuous_t
        )  # [batch_size, vocab_size, vocab_size]

        # Sample from categorical distribution for each token
        x_t = torch.zeros_like(x_start)

        for i in range(seq_len):
            # Get starting tokens for this position
            start_tokens = x_start[:, i]  # [batch_size]

            # Get transition probabilities for these tokens
            # transition_probs[b, :, start_tokens[b]] gives probability of transitioning FROM start_tokens[b]
            probs = transition_probs[
                torch.arange(batch_size), :, start_tokens
            ]  # [batch_size, vocab_size]

            # Sample from categorical distribution
            x_t[:, i] = torch.multinomial(probs, 1).squeeze(-1)

        return x_t

    def q_posterior_mean_variance(
        self, x_start: Tensor, x_t: Tensor, t: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        Compute q(x_{t-1} | x_t, x_0) for the reverse process.

        This is used in the discrete Tweedie formula for optimal denoising.

        Args:
            x_start: Clean data [batch_size, seq_len]
            x_t: Noisy data [batch_size, seq_len]
            t: Time indices [batch_size]

        Returns:
            Posterior mean and variance for q(x_{t-1} | x_t, x_0)
        """
        # For discrete case, return transition probabilities
        # This is a placeholder - full implementation would compute exact posterior
        continuous_t = (t - 1).float() / self.num_timesteps
        continuous_t = torch.clamp(continuous_t, 0, 1)

        posterior_probs = self.transition_matrix(continuous_t)

        # Return probabilities and dummy variance
        return posterior_probs, torch.ones_like(posterior_probs)


def create_transition_matrix(
    matrix_type: str,
    vocab_size: int,
    mask_token_id: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> DiscreteTransitionMatrix:
    """
    Factory function to create transition matrices.

    Args:
        matrix_type: "uniform" or "absorb"
        vocab_size: Size of vocabulary
        mask_token_id: Required for absorbing matrix
        device: Device to place matrix on

    Returns:
        Initialized transition matrix
    """
    if matrix_type == "uniform":
        return UniformTransitionMatrix(vocab_size, device)
    elif matrix_type == "absorb":
        if mask_token_id is None:
            raise ValueError("mask_token_id required for absorbing matrix")
        return AbsorbingTransitionMatrix(vocab_size, mask_token_id, device)
    else:
        raise ValueError(f"Unknown matrix type: {matrix_type}")


# Example usage and testing functions
def test_transition_matrices():
    """Test transition matrix implementations."""
    vocab_size = 1000
    mask_token_id = 0
    device = DeviceManager.get_device()

    # Test uniform matrix
    print("Testing UniformTransitionMatrix...")
    uniform_matrix = UniformTransitionMatrix(vocab_size, device)
    uniform_matrix.validate_matrix_properties()

    # Test absorbing matrix
    print("Testing AbsorbingTransitionMatrix...")
    absorb_matrix = AbsorbingTransitionMatrix(vocab_size, mask_token_id, device)
    absorb_matrix.validate_matrix_properties()

    # Test forward process
    print("Testing DiscreteForwardProcess...")
    forward_process = DiscreteForwardProcess(uniform_matrix)

    # Test sampling
    batch_size, seq_len = 4, 16
    x_start = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    t = torch.randint(0, 1000, (batch_size,), device=device)

    x_t = forward_process.q_sample(x_start, t)
    print(f"Forward sampling successful: {x_start.shape} -> {x_t.shape}")

    print("All tests passed!")


if __name__ == "__main__":
    test_transition_matrices()
