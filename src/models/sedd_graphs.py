"""
Graph-based transition matrices for SEDD matching the reference implementation.

Based on the official SEDD repository:
https://github.com/louaaron/Score-Entropy-Discrete-Diffusion

This module implements the exact graph formulation used in the reference,
ensuring mathematical correctness and compatibility.
"""

import logging
import math
from abc import ABC, abstractmethod
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)


class Graph(nn.Module, ABC):
    """
    Abstract base class for discrete diffusion graphs.

    Matches the interface from the official SEDD implementation.
    Each graph defines transition rates and closed-form transition probabilities.
    """

    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = vocab_size  # For compatibility with reference code

    @abstractmethod
    def rate(self, i: Tensor) -> Tensor:
        """
        Compute the rate matrix row for state i.

        Args:
            i: State indices [..., ]

        Returns:
            Rate vector [batch_dims..., vocab_size] where rate[..., j] = Q[i, j]
        """
        pass

    @abstractmethod
    def transition(self, i: Tensor, sigma: Tensor) -> Tensor:
        """
        Compute transition probabilities from state i after time σ.

        Args:
            i: Starting state indices [batch_dims...]
            sigma: Time parameter [batch_dims...]

        Returns:
            Transition probabilities [batch_dims..., vocab_size]
        """
        pass

    def sample(self, i: Tensor, sigma: Tensor) -> Tensor:
        """
        Sample next state given current state and time.

        Args:
            i: Current state [batch_dims...]
            sigma: Time parameter [batch_dims...]

        Returns:
            Sampled next state [batch_dims...]
        """
        probs = self.transition(i, sigma)
        return torch.multinomial(probs.view(-1, self.vocab_size), 1).view_as(i)

    def matrix_exponential(self, sigma: Tensor) -> Tensor:
        """
        Compute matrix exponential for sampling.
        Uses the transition method with all possible starting states.

        Args:
            sigma: Time parameter [batch_dims...]

        Returns:
            Matrix exponential [batch_dims..., vocab_size, vocab_size]
        """
        batch_shape = sigma.shape
        device = sigma.device

        # Create matrix for all transitions
        result = torch.zeros(*batch_shape, self.vocab_size, self.vocab_size, device=device)

        # For each starting state, get transition probabilities
        for i in range(self.vocab_size):
            start_state = torch.full(batch_shape, i, dtype=torch.long, device=device)
            transition_probs = self.transition(start_state, sigma)  # [batch_dims..., vocab_size]
            result[..., :, i] = transition_probs

        return result

    def get_stationary_distribution(self) -> Tensor:
        """Get the stationary distribution π where πQ = 0."""
        # Default: uniform distribution
        return torch.ones(self.vocab_size) / self.vocab_size


class Uniform(Graph):
    """
    Uniform transition graph from SEDD reference implementation.

    All states transition to all other states with equal rate.
    Matches the reference implementation exactly.
    """

    def rate(self, i: Tensor) -> Tensor:
        """
        Compute uniform rate matrix row.

        Rate from state i to state j:
        - Q[i, j] = 1/vocab_size for j ≠ i
        - Q[i, i] = -(vocab_size-1)/vocab_size
        """
        batch_shape = i.shape
        device = i.device

        # Create uniform rate vector: all entries = 1/vocab_size
        rate_vec = torch.ones(*batch_shape, self.vocab_size, device=device) / self.vocab_size

        # Set diagonal to make rows sum to zero
        diagonal_value = -(self.vocab_size - 1) / self.vocab_size
        rate_vec = rate_vec.scatter(-1, i.unsqueeze(-1), diagonal_value)

        return rate_vec

    def transition(self, i: Tensor, sigma: Tensor) -> Tensor:
        """
        Compute uniform transition probabilities.

        Uses closed-form solution for exp(σQ):
        P[i,j] = (1-exp(-σ))/vocab_size + exp(-σ) * δ[i,j]
        """
        batch_shape = i.shape
        device = i.device

        # Expand sigma to match batch dimensions
        if sigma.dim() < len(batch_shape):
            sigma = sigma.view(*([1] * (len(batch_shape) - sigma.dim())), *sigma.shape)
            sigma = sigma.expand(*batch_shape)

        # Compute transition probabilities
        # Off-diagonal: (1 - exp(-σ)) / vocab_size
        exp_neg_sigma = torch.exp(-sigma)
        off_diag_prob = (1 - exp_neg_sigma) / self.vocab_size

        # Create probability matrix
        trans_probs = off_diag_prob.unsqueeze(-1).expand(*batch_shape, self.vocab_size).clone()

        # Set diagonal: off_diagonal + exp(-σ)
        diagonal_prob = off_diag_prob + exp_neg_sigma
        trans_probs.scatter_(-1, i.unsqueeze(-1), diagonal_prob.unsqueeze(-1))

        return trans_probs

    def get_stationary_distribution(self) -> Tensor:
        """Uniform distribution is stationary for uniform graph."""
        return torch.ones(self.vocab_size) / self.vocab_size


class Absorbing(Graph):
    """
    Absorbing transition graph from SEDD reference implementation.

    All states transition to a designated absorbing state (typically [MASK]).
    Matches the reference implementation exactly.
    """

    def __init__(self, vocab_size: int, absorbing_state: int = 0):
        super().__init__(vocab_size)
        self.absorbing_state = absorbing_state

    def rate(self, i: Tensor) -> Tensor:
        """
        Compute absorbing rate matrix row.

        Rate from state i:
        - Q[i, absorbing] = 1 for i ≠ absorbing
        - Q[i, i] = -1 for i ≠ absorbing
        - Q[absorbing, absorbing] = 0
        """
        batch_shape = i.shape
        device = i.device

        # Initialize rate vector to zeros
        rate_vec = torch.zeros(*batch_shape, self.vocab_size, device=device)

        # Non-absorbing states: rate 1 to absorbing state, -1 to self
        is_non_absorbing = i != self.absorbing_state

        if is_non_absorbing.any():
            # Set rate to absorbing state
            rate_vec[is_non_absorbing, self.absorbing_state] = 1.0

            # Set diagonal to -1 for non-absorbing states
            non_abs_indices = i[is_non_absorbing]
            batch_indices = torch.where(is_non_absorbing)
            if len(batch_indices) > 0:
                if len(batch_indices) == 1:  # 1D case
                    rate_vec[batch_indices[0], non_abs_indices] = -1.0
                else:  # Multi-dimensional case
                    for idx, state in zip(zip(*batch_indices), non_abs_indices.flatten()):
                        rate_vec[idx + (state.item(),)] = -1.0

        return rate_vec

    def transition(self, i: Tensor, sigma: Tensor) -> Tensor:
        """
        Compute absorbing transition probabilities.

        For absorbing graph:
        - P[i, absorbing] = 1 - exp(-σ) for i ≠ absorbing
        - P[i, i] = exp(-σ) for i ≠ absorbing
        - P[absorbing, absorbing] = 1
        """
        batch_shape = i.shape
        device = i.device

        # Expand sigma to match batch dimensions
        if sigma.dim() < len(batch_shape):
            sigma = sigma.view(*([1] * (len(batch_shape) - sigma.dim())), *sigma.shape)
            sigma = sigma.expand(*batch_shape)

        # Initialize probability matrix
        trans_probs = torch.zeros(*batch_shape, self.vocab_size, device=device)

        # Compute exp(-σ)
        exp_neg_sigma = torch.exp(-sigma)

        # Handle non-absorbing states
        is_non_absorbing = i != self.absorbing_state

        if is_non_absorbing.any():
            # Probability of staying in current state
            current_state_prob = exp_neg_sigma[is_non_absorbing]
            non_abs_i = i[is_non_absorbing]

            # Set probability for current state
            batch_indices = torch.where(is_non_absorbing)
            if len(batch_indices) == 1:  # 1D case
                trans_probs[batch_indices[0], non_abs_i] = current_state_prob
            else:  # Multi-dimensional case
                for idx, state, prob in zip(
                    zip(*batch_indices), non_abs_i.flatten(), current_state_prob.flatten()
                ):
                    trans_probs[idx + (state.item(),)] = prob.item()

            # Probability of transitioning to absorbing state
            absorbing_prob = 1 - current_state_prob
            trans_probs[is_non_absorbing, self.absorbing_state] = absorbing_prob

        # Handle absorbing state (stays in absorbing state with probability 1)
        is_absorbing = i == self.absorbing_state
        if is_absorbing.any():
            trans_probs[is_absorbing, self.absorbing_state] = 1.0

        return trans_probs

    def get_stationary_distribution(self) -> Tensor:
        """All mass concentrates on absorbing state."""
        dist = torch.zeros(self.vocab_size)
        dist[self.absorbing_state] = 1.0
        return dist


class ContinuousTimeDiscreteDiffusion(nn.Module):
    """
    Continuous-time discrete diffusion process using graph-based transitions.

    Implements the proper continuous-time formulation from SEDD paper
    instead of discrete timesteps.
    """

    def __init__(
        self,
        graph: Graph,
        schedule_type: str = "linear",
        sigma_min: float = 1e-4,
        sigma_max: float = 20.0,
        num_timesteps: int = 1000,
    ):
        super().__init__()
        self.graph = graph
        self.schedule_type = schedule_type
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.num_timesteps = num_timesteps

        # Create noise schedule σ(t)
        self.register_buffer("sigma_schedule", self._create_schedule())

    def _create_schedule(self) -> Tensor:
        """Create noise schedule σ(t) for continuous time."""
        if self.schedule_type == "linear":
            return torch.linspace(self.sigma_min, self.sigma_max, self.num_timesteps)
        elif self.schedule_type == "geometric":
            return torch.logspace(
                math.log10(self.sigma_min), math.log10(self.sigma_max), self.num_timesteps
            )
        elif self.schedule_type == "cosine":
            # Cosine schedule adapted for continuous time
            steps = torch.linspace(0, 1, self.num_timesteps)
            return self.sigma_min + (self.sigma_max - self.sigma_min) * (
                1 - torch.cos(steps * math.pi / 2)
            )
        else:
            raise ValueError(f"Unknown schedule type: {self.schedule_type}")

    def sigma(self, t: Tensor) -> Tensor:
        """
        Get noise level σ(t) for continuous time t ∈ [0, 1].

        Args:
            t: Continuous time values [batch_dims...]

        Returns:
            Noise levels σ(t) [batch_dims...]
        """
        # Interpolate in the schedule
        t_scaled = t * (self.num_timesteps - 1)
        t_floor = torch.floor(t_scaled).long()
        t_ceil = torch.ceil(t_scaled).long()

        # Handle edge cases
        t_floor = torch.clamp(t_floor, 0, self.num_timesteps - 1)
        t_ceil = torch.clamp(t_ceil, 0, self.num_timesteps - 1)

        # Linear interpolation
        alpha = t_scaled - t_floor.float()
        sigma_floor = self.sigma_schedule[t_floor]
        sigma_ceil = self.sigma_schedule[t_ceil]

        return sigma_floor + alpha * (sigma_ceil - sigma_floor)

    def sample_time(self, batch_size: int, device: torch.device) -> Tensor:
        """Sample random times for training."""
        return torch.rand(batch_size, device=device)

    def q_sample(self, x_start: Tensor, t: Tensor) -> Tensor:
        """
        Sample from q(x_t | x_0) using the graph transitions.

        Args:
            x_start: Clean data [batch_size, seq_len]
            t: Continuous time [batch_size]

        Returns:
            Noisy samples [batch_size, seq_len]
        """
        batch_size, seq_len = x_start.shape

        # Get noise levels
        sigma_t = self.sigma(t)  # [batch_size]

        # Sample for each token position
        x_t = torch.zeros_like(x_start)

        for i in range(seq_len):
            # Get starting tokens for this position
            start_tokens = x_start[:, i]  # [batch_size]

            # Sample using graph transitions
            x_t[:, i] = self.graph.sample(start_tokens, sigma_t)

        return x_t

    def get_transition_probs(self, x_start: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        """
        Get transition probabilities p(x_t | x_0) for loss computation.

        Args:
            x_start: Clean tokens [batch_size, seq_len]
            x_t: Noisy tokens [batch_size, seq_len]
            t: Time values [batch_size]

        Returns:
            Transition probabilities [batch_size, seq_len, vocab_size]
        """
        batch_size, seq_len = x_start.shape
        vocab_size = self.graph.vocab_size

        # Get noise levels
        sigma_t = self.sigma(t)  # [batch_size]

        # Compute transition probabilities for each position
        all_probs = []

        for i in range(seq_len):
            start_tokens = x_start[:, i]  # [batch_size]
            probs = self.graph.transition(start_tokens, sigma_t)  # [batch_size, vocab_size]
            all_probs.append(probs)

        return torch.stack(all_probs, dim=1)  # [batch_size, seq_len, vocab_size]


def create_sedd_graph(graph_type: str, vocab_size: int, **kwargs) -> Graph:
    """
    Factory function to create SEDD graphs.

    Args:
        graph_type: "uniform" or "absorbing"
        vocab_size: Vocabulary size
        **kwargs: Additional graph-specific arguments

    Returns:
        Configured graph
    """
    if graph_type == "uniform":
        return Uniform(vocab_size)
    elif graph_type == "absorbing":
        absorbing_state = kwargs.get("absorbing_state", 0)
        return Absorbing(vocab_size, absorbing_state)
    else:
        raise ValueError(f"Unknown graph type: {graph_type}")


def create_continuous_diffusion(graph: Graph, **config) -> ContinuousTimeDiscreteDiffusion:
    """
    Factory function to create continuous-time discrete diffusion.

    Args:
        graph: Graph defining transitions
        **config: Diffusion configuration

    Returns:
        Configured continuous diffusion process
    """
    return ContinuousTimeDiscreteDiffusion(graph, **config)


# Example usage and testing
if __name__ == "__main__":
    # Test graph implementations
    vocab_size = 100
    from ..utils import DeviceManager

    device = DeviceManager.get_device()

    print("Testing Uniform graph...")
    uniform_graph = Uniform(vocab_size)

    # Test rate computation
    i = torch.randint(0, vocab_size, (4,), device=device)
    rates = uniform_graph.rate(i)
    print(f"Rate shape: {rates.shape}")
    print(f"Rate row sums: {rates.sum(dim=-1)}")  # Should be close to 0

    # Test transition computation
    sigma = torch.rand(4, device=device)
    probs = uniform_graph.transition(i, sigma)
    print(f"Transition shape: {probs.shape}")
    print(f"Transition sums: {probs.sum(dim=-1)}")  # Should be 1

    print("\nTesting Absorbing graph...")
    absorbing_graph = Absorbing(vocab_size, absorbing_state=0)

    rates = absorbing_graph.rate(i)
    probs = absorbing_graph.transition(i, sigma)
    print(f"Absorbing transition shape: {probs.shape}")
    print(f"Absorbing transition sums: {probs.sum(dim=-1)}")

    print("\nTesting continuous diffusion...")
    diffusion = ContinuousTimeDiscreteDiffusion(uniform_graph)

    # Test sampling
    batch_size, seq_len = 4, 16
    x_start = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    t = torch.rand(batch_size, device=device)

    x_t = diffusion.q_sample(x_start, t)
    print(f"Diffusion sampling shape: {x_t.shape}")

    probs = diffusion.get_transition_probs(x_start, x_t, t)
    print(f"Transition probabilities shape: {probs.shape}")

    print("Graph tests completed successfully!")
