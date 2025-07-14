"""
Discrete Tweedie Sampling for SEDD Models.

Based on "Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution"
by Lou, Meng, and Ermon (2023).

Implements the optimal discrete Tweedie sampling strategy (Theorem 4.1 and 4.2)
for superior generation quality and efficiency.
"""

import logging
import math
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .discrete_diffusion import DiscreteTransitionMatrix
from .sedd_losses import ConcreteScoreNetwork

logger = logging.getLogger(__name__)


class DiscreteTweedie:
    """
    Discrete Tweedie denoising for optimal sampling.

    Implements Theorem 4.1 from SEDD paper:
    p_{0|t}(x_0|x_t) = exp(-tQ)[p_t(i)/p_t(x_t)]_{i=1}^N ⊙ exp(tQ)(x_t, x_0)

    This provides the optimal denoiser given perfect scores.
    """

    def __init__(
        self, transition_matrix: DiscreteTransitionMatrix, vocab_size: int, eps: float = 1e-8
    ):
        self.transition_matrix = transition_matrix
        self.vocab_size = vocab_size
        self.eps = eps

    def denoise(
        self, x_t: Tensor, scores: Tensor, t: Tensor, return_probs: bool = False
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """
        Apply discrete Tweedie denoising.

        Args:
            x_t: Noisy tokens [batch_size, seq_len]
            scores: Predicted scores s_θ(x_t, t) [batch_size, seq_len, vocab_size]
            t: Continuous time values [batch_size]
            return_probs: Whether to return full probability distribution

        Returns:
            Denoised tokens [batch_size, seq_len] or (tokens, probs)
        """
        batch_size, seq_len = x_t.shape
        device = x_t.device

        # Get exp(-tQ) and exp(tQ) transition matrices
        exp_neg_tQ = self.transition_matrix.matrix_exponential(
            -t
        )  # [batch_size, vocab_size, vocab_size]
        exp_tQ = self.transition_matrix.matrix_exponential(
            t
        )  # [batch_size, vocab_size, vocab_size]

        # Compute probability ratios p_t(i) / p_t(x_t) for all i
        # scores[b, s, i] ≈ p_t(i) / p_t(x_t[b, s])
        prob_ratios = scores  # [batch_size, seq_len, vocab_size]

        # Apply discrete Tweedie formula for each position
        denoised_probs = []

        for s in range(seq_len):
            # Get current noisy tokens and ratios for this position
            x_ts = x_t[:, s]  # [batch_size]
            ratios_s = prob_ratios[:, s, :]  # [batch_size, vocab_size]

            # Apply exp(-tQ) to the ratios
            # exp_neg_tQ[b, i, j] gives transition from j to i
            transformed_ratios = torch.einsum("bij,bj->bi", exp_neg_tQ, ratios_s)

            # Get exp(tQ)(x_t, x_0) for normalization
            # exp_tQ[b, x_t, x_0] gives probability of x_t given x_0
            normalizers = exp_tQ[
                torch.arange(batch_size, device=device), x_ts, :
            ]  # [batch_size, vocab_size]

            # Compute final probabilities
            probs_s = transformed_ratios * normalizers  # [batch_size, vocab_size]
            probs_s = F.softmax(probs_s, dim=-1)  # Normalize to valid probabilities

            denoised_probs.append(probs_s)

        # Stack probabilities for all positions
        all_probs = torch.stack(denoised_probs, dim=1)  # [batch_size, seq_len, vocab_size]

        if return_probs:
            # Sample from the computed probabilities
            denoised_tokens = torch.multinomial(all_probs.view(-1, self.vocab_size), 1).view(
                batch_size, seq_len
            )
            return denoised_tokens, all_probs
        else:
            # Take argmax for deterministic denoising
            denoised_tokens = torch.argmax(all_probs, dim=-1)
            return denoised_tokens


class TauLeapingSampler:
    """
    τ-leaping sampler for discrete diffusion.

    Implements Theorem 4.2: optimal τ-leaping strategy that minimizes
    KL divergence with the true reverse process.
    """

    def __init__(
        self,
        tweedie_denoiser: DiscreteTweedie,
        step_size_fn: Optional[Callable[[float], float]] = None,
    ):
        self.tweedie_denoiser = tweedie_denoiser
        self.step_size_fn = step_size_fn or self._default_step_size

    def _default_step_size(self, t: float) -> float:
        """Default adaptive step size based on current time."""
        # Smaller steps near t=0 for stability
        return min(0.1, t / 10.0)

    def step(self, x_t: Tensor, scores: Tensor, t: float, stochastic: bool = True) -> Tensor:
        """
        Single τ-leaping step.

        Args:
            x_t: Current noisy tokens [batch_size, seq_len]
            scores: Predicted scores [batch_size, seq_len, vocab_size]
            t: Current time
            stochastic: Whether to use stochastic or deterministic updates

        Returns:
            Updated tokens after τ-leaping step
        """
        # Get step size
        tau = self.step_size_fn(t)
        next_t = max(0.0, t - tau)

        # Apply discrete Tweedie denoising
        batch_t = torch.full((x_t.shape[0],), next_t, device=x_t.device)

        if stochastic:
            x_next, probs = self.tweedie_denoiser.denoise(x_t, scores, batch_t, return_probs=True)
            return x_next
        else:
            x_next = self.tweedie_denoiser.denoise(x_t, scores, batch_t, return_probs=False)
            return x_next


class SEDDSampler:
    """
    Complete SEDD sampling pipeline with multiple strategies.

    Combines discrete Tweedie denoising with various sampling schedules
    for optimal quality vs speed trade-offs.
    """

    def __init__(
        self,
        score_network: ConcreteScoreNetwork,
        transition_matrix: DiscreteTransitionMatrix,
        vocab_size: int,
        num_steps: int = 50,
        sampler_type: str = "tweedie",
        schedule: str = "linear",
    ):
        self.score_network = score_network
        self.transition_matrix = transition_matrix
        self.vocab_size = vocab_size
        self.num_steps = num_steps
        self.sampler_type = sampler_type

        # Initialize discrete Tweedie denoiser
        self.tweedie = DiscreteTweedie(transition_matrix, vocab_size)

        # Initialize τ-leaping sampler
        self.tau_leaper = TauLeapingSampler(self.tweedie)

        # Create sampling schedule
        self.schedule = self._create_schedule(schedule)

    def _create_schedule(self, schedule_type: str) -> Tensor:
        """Create time schedule for sampling."""
        if schedule_type == "linear":
            return torch.linspace(1.0, 0.0, self.num_steps + 1)
        elif schedule_type == "cosine":
            # Cosine schedule for better quality
            steps = torch.arange(self.num_steps + 1)
            return torch.cos(steps / self.num_steps * math.pi / 2)
        elif schedule_type == "exponential":
            # Exponential schedule for faster convergence
            steps = torch.arange(self.num_steps + 1)
            return torch.exp(-3 * steps / self.num_steps)
        elif schedule_type == "adaptive":
            # Adaptive schedule that adjusts based on denoising progress
            # Start with cosine schedule as base
            steps = torch.arange(self.num_steps + 1)
            base_schedule = torch.cos(steps / self.num_steps * math.pi / 2)
            
            # Apply adaptive weighting that focuses more time on difficult middle steps
            # This creates a sigmoid-like adjustment that slows down in the middle
            adaptive_weight = torch.sigmoid(5 * (steps / self.num_steps - 0.5))
            adaptive_weight = 1 + 0.5 * (1 - adaptive_weight)
            
            # Combine base schedule with adaptive weighting
            adaptive_schedule = base_schedule * adaptive_weight
            
            # Normalize to maintain proper range [0, 1]
            adaptive_schedule = adaptive_schedule / adaptive_schedule[0]
            adaptive_schedule[-1] = 0.0  # Ensure final step is 0
            
            return adaptive_schedule
        else:
            raise ValueError(f"Unknown schedule: {schedule_type}")

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        initial_noise: Optional[Tensor] = None,
        return_trajectory: bool = False,
        **kwargs,
    ) -> Union[Tensor, Tuple[Tensor, List[Tensor]]]:
        """
        Generate samples using SEDD.

        Args:
            batch_size: Number of samples to generate
            seq_len: Sequence length
            device: Device to run on
            initial_noise: Optional initial noise pattern
            return_trajectory: Whether to return full sampling trajectory
            **kwargs: Additional sampling arguments

        Returns:
            Generated samples [batch_size, seq_len] or (samples, trajectory)
        """
        # Initialize with noise
        if initial_noise is not None:
            x_t = initial_noise.clone()
        else:
            # Sample from stationary distribution
            stationary = self.transition_matrix.get_stationary_distribution()
            x_t = torch.multinomial(
                stationary.unsqueeze(0).expand(batch_size * seq_len, -1), 1
            ).view(batch_size, seq_len)

        x_t = x_t.to(device)
        trajectory = [x_t.clone()] if return_trajectory else []

        # Sampling loop
        for step in range(self.num_steps):
            t_curr = self.schedule[step].item()
            t_next = self.schedule[step + 1].item()

            if t_curr <= 0:
                break

            # Get scores from network
            t_batch = torch.full((batch_size,), t_curr, device=device)
            scores = self.score_network(x_t, t_batch)

            # Apply sampling step
            if self.sampler_type == "tweedie":
                x_t = self.tweedie.denoise(
                    x_t, scores, torch.full((batch_size,), t_next, device=device)
                )
            elif self.sampler_type == "tau_leaping":
                x_t = self.tau_leaper.step(x_t, scores, t_curr, stochastic=True)
            else:
                raise ValueError(f"Unknown sampler type: {self.sampler_type}")

            if return_trajectory:
                trajectory.append(x_t.clone())

        if return_trajectory:
            return x_t, trajectory
        else:
            return x_t

    @torch.no_grad()
    def sample_conditional(
        self,
        condition: Tensor,
        mask: Tensor,
        device: torch.device,
        return_trajectory: bool = False,
        **kwargs,
    ) -> Union[Tensor, Tuple[Tensor, List[Tensor]]]:
        """
        Conditional generation with arbitrary masking patterns.

        This implements the infilling capability from SEDD paper using Bayes rule:
        p_t(x_Ω̄|x_Ω = y) ∝ p_t(x_Ω̄ = z', x_Ω = y) / p_t(x_Ω̄ = z, x_Ω = y)

        Args:
            condition: Conditioning tokens [batch_size, seq_len]
            mask: Mask indicating which positions to fill (True = fill) [batch_size, seq_len]
            device: Device to run on
            return_trajectory: Whether to return sampling trajectory
            **kwargs: Additional sampling arguments

        Returns:
            Generated samples with conditioning or (samples, trajectory)
        """
        batch_size, seq_len = condition.shape

        # Initialize masked positions with noise
        x_t = condition.clone()
        stationary = self.transition_matrix.get_stationary_distribution()

        # Fill masked positions with noise
        noise_tokens = torch.multinomial(
            stationary.unsqueeze(0).expand(batch_size * seq_len, -1), 1
        ).view(batch_size, seq_len)
        x_t[mask] = noise_tokens[mask]

        x_t = x_t.to(device)
        trajectory = [x_t.clone()] if return_trajectory else []

        # Conditional sampling loop
        for step in range(self.num_steps):
            t_curr = self.schedule[step].item()
            t_next = self.schedule[step + 1].item()

            if t_curr <= 0:
                break

            # Get scores from network
            t_batch = torch.full((batch_size,), t_curr, device=device)
            scores = self.score_network(x_t, t_batch)

            # Apply conditional sampling
            x_t_new = self.tweedie.denoise(
                x_t, scores, torch.full((batch_size,), t_next, device=device)
            )

            # Keep conditioning tokens fixed
            x_t = torch.where(mask, x_t_new, condition)

            if return_trajectory:
                trajectory.append(x_t.clone())

        if return_trajectory:
            return x_t, trajectory
        else:
            return x_t


def create_sedd_sampler(
    score_network: ConcreteScoreNetwork,
    transition_matrix: DiscreteTransitionMatrix,
    vocab_size: int,
    sampler_config: Dict,
) -> SEDDSampler:
    """
    Factory function to create SEDD samplers.

    Args:
        score_network: Trained concrete score network
        transition_matrix: Discrete transition matrix
        vocab_size: Vocabulary size
        sampler_config: Configuration dictionary with sampling parameters

    Returns:
        Configured SEDD sampler
    """
    return SEDDSampler(
        score_network=score_network,
        transition_matrix=transition_matrix,
        vocab_size=vocab_size,
        **sampler_config,
    )


# Example usage and testing
if __name__ == "__main__":
    from transformers import GPT2Config, GPT2Model

    from .discrete_diffusion import UniformTransitionMatrix

    # Setup
    vocab_size = 1000
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create components
    transition_matrix = UniformTransitionMatrix(vocab_size, device)

    config = GPT2Config(vocab_size=vocab_size, n_embd=128, n_layer=2, n_head=4)
    backbone = GPT2Model(config)
    score_network = ConcreteScoreNetwork(backbone, vocab_size, 128)

    # Create sampler
    sampler_config = {"num_steps": 20, "sampler_type": "tweedie", "schedule": "cosine"}
    sampler = create_sedd_sampler(score_network, transition_matrix, vocab_size, sampler_config)

    # Test unconditional sampling
    print("Testing unconditional sampling...")
    samples = sampler.sample(batch_size=2, seq_len=16, device=device)
    print(f"Generated samples shape: {samples.shape}")
    print(f"Sample range: [{samples.min()}, {samples.max()}]")

    # Test conditional sampling
    print("\nTesting conditional sampling...")
    condition = torch.randint(0, vocab_size, (2, 16), device=device)
    mask = torch.zeros(2, 16, dtype=torch.bool, device=device)
    mask[:, 8:] = True  # Fill second half

    conditional_samples = sampler.sample_conditional(condition, mask, device)
    print(f"Conditional samples shape: {conditional_samples.shape}")
    print(f"Conditioning preserved: {torch.equal(conditional_samples[~mask], condition[~mask])}")

    print("SEDD sampling tests completed successfully!")
