"""
SEDD-Specific MLflow Metrics

Custom metrics for tracking Score Entropy Discrete Diffusion model performance,
including score entropy components, transition matrix properties, and sampling efficiency.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)


@dataclass
class SEDDMetrics:
    """Container for SEDD-specific metrics."""
    
    # Score entropy components
    score_entropy: float
    score_magnitude: float
    ratio_accuracy: float
    entropy_reduction: float
    
    # Transition matrix metrics
    transition_entropy: float
    stationary_distance: float
    mixing_time_estimate: float
    
    # Sampling efficiency
    effective_sample_size: float
    acceptance_rate: float
    tau_leaping_efficiency: float
    
    # Discrete-specific metrics
    vocabulary_coverage: float
    rare_token_score_accuracy: float
    position_wise_entropy: Dict[int, float]
    
    # Diffusion path metrics
    forward_kl_divergence: float
    reverse_kl_divergence: float
    path_straightness: float
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to flat dictionary for MLflow logging."""
        metrics = {
            "sedd.score_entropy": self.score_entropy,
            "sedd.score_magnitude": self.score_magnitude,
            "sedd.ratio_accuracy": self.ratio_accuracy,
            "sedd.entropy_reduction": self.entropy_reduction,
            "sedd.transition_entropy": self.transition_entropy,
            "sedd.stationary_distance": self.stationary_distance,
            "sedd.mixing_time_estimate": self.mixing_time_estimate,
            "sedd.effective_sample_size": self.effective_sample_size,
            "sedd.acceptance_rate": self.acceptance_rate,
            "sedd.tau_leaping_efficiency": self.tau_leaping_efficiency,
            "sedd.vocabulary_coverage": self.vocabulary_coverage,
            "sedd.rare_token_score_accuracy": self.rare_token_score_accuracy,
            "sedd.forward_kl_divergence": self.forward_kl_divergence,
            "sedd.reverse_kl_divergence": self.reverse_kl_divergence,
            "sedd.path_straightness": self.path_straightness,
        }
        
        # Add position-wise entropy
        for pos, entropy in self.position_wise_entropy.items():
            if pos < 10:  # Limit to first 10 positions to avoid metric explosion
                metrics[f"sedd.position_{pos}_entropy"] = entropy
        
        return metrics


class SEDDMLflowTracker:
    """
    Tracks SEDD-specific metrics and logs them to MLflow.
    
    This tracker computes metrics specific to discrete diffusion models using
    the score entropy formulation, including detailed analysis of the score
    network's performance and the discrete diffusion process.
    """
    
    def __init__(
        self,
        vocab_size: int,
        num_timesteps: int,
        track_rare_tokens: bool = True,
        rare_token_threshold: float = 0.01,
        compute_mixing_time: bool = True,
    ):
        """
        Initialize SEDD MLflow tracker.
        
        Args:
            vocab_size: Size of vocabulary
            num_timesteps: Number of diffusion timesteps
            track_rare_tokens: Whether to track rare token performance
            rare_token_threshold: Threshold for rare token classification
            compute_mixing_time: Whether to estimate mixing time
        """
        self.vocab_size = vocab_size
        self.num_timesteps = num_timesteps
        self.track_rare_tokens = track_rare_tokens
        self.rare_token_threshold = rare_token_threshold
        self.compute_mixing_time = compute_mixing_time
        
        # Token frequency tracking
        self.token_counts = torch.zeros(vocab_size)
        self.total_tokens = 0
        
    def compute_score_entropy_metrics(
        self,
        scores: Tensor,
        targets: Tensor,
        transition_probs: Tensor,
        timesteps: Tensor,
    ) -> Dict[str, float]:
        """
        Compute metrics related to score entropy loss components.
        
        Args:
            scores: Predicted scores [batch_size, seq_len, vocab_size]
            targets: Target tokens [batch_size, seq_len]
            transition_probs: True transition probabilities [batch_size, seq_len, vocab_size]
            timesteps: Timestep indices [batch_size]
            
        Returns:
            Dictionary of score entropy metrics
        """
        batch_size, seq_len, vocab_size = scores.shape
        
        # Compute score magnitudes
        score_magnitude = scores.mean().item()
        
        # Compute accuracy of probability ratio predictions
        # True ratios: p(y|x_0) / p(x_t|x_0)
        p_xt_given_x0 = transition_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        true_ratios = transition_probs / (p_xt_given_x0.unsqueeze(-1) + 1e-8)
        
        # Ratio accuracy (how well scores approximate true ratios)
        ratio_errors = F.mse_loss(scores, true_ratios, reduction='none')
        ratio_accuracy = 1.0 - torch.tanh(ratio_errors.mean()).item()
        
        # Score entropy (using the score entropy formula)
        score_entropy = self._compute_score_entropy(scores, true_ratios)
        
        # Entropy reduction through diffusion
        initial_entropy = -torch.sum(
            transition_probs * torch.log(transition_probs + 1e-8), dim=-1
        ).mean()
        
        final_scores = F.softmax(scores, dim=-1)
        final_entropy = -torch.sum(
            final_scores * torch.log(final_scores + 1e-8), dim=-1
        ).mean()
        
        entropy_reduction = (initial_entropy - final_entropy).item()
        
        return {
            "score_entropy": score_entropy,
            "score_magnitude": score_magnitude,
            "ratio_accuracy": ratio_accuracy,
            "entropy_reduction": entropy_reduction,
        }
    
    def compute_transition_matrix_metrics(
        self,
        transition_matrix: Tensor,
        stationary_dist: Optional[Tensor] = None,
    ) -> Dict[str, float]:
        """
        Compute metrics for the transition matrix properties.
        
        Args:
            transition_matrix: Transition matrix [vocab_size, vocab_size] or batched
            stationary_dist: Optional known stationary distribution
            
        Returns:
            Dictionary of transition matrix metrics
        """
        if transition_matrix.dim() > 2:
            # Use first in batch for analysis
            transition_matrix = transition_matrix[0]
        
        # Transition entropy (how uniform are transitions)
        trans_probs = F.softmax(transition_matrix, dim=0)
        transition_entropy = -torch.sum(
            trans_probs * torch.log(trans_probs + 1e-8)
        ).item() / self.vocab_size
        
        # Distance from stationary distribution
        if stationary_dist is None:
            stationary_dist = torch.ones(self.vocab_size) / self.vocab_size
        
        # Power method to estimate stationary distribution
        estimated_stationary = self._estimate_stationary_distribution(transition_matrix)
        stationary_distance = F.l1_loss(estimated_stationary, stationary_dist).item()
        
        # Mixing time estimate (spectral gap based)
        mixing_time = self._estimate_mixing_time(transition_matrix) if self.compute_mixing_time else 0.0
        
        return {
            "transition_entropy": transition_entropy,
            "stationary_distance": stationary_distance,
            "mixing_time_estimate": mixing_time,
        }
    
    def compute_sampling_efficiency_metrics(
        self,
        sampling_trajectory: List[Tensor],
        sampling_times: List[float],
        tau_values: Optional[List[float]] = None,
    ) -> Dict[str, float]:
        """
        Compute metrics for sampling efficiency.
        
        Args:
            sampling_trajectory: List of states during sampling
            sampling_times: Time taken at each step
            tau_values: Optional tau-leaping step sizes
            
        Returns:
            Dictionary of efficiency metrics
        """
        num_steps = len(sampling_trajectory)
        
        # Effective sample size (unique states / total states)
        unique_states = set()
        for state in sampling_trajectory:
            unique_states.add(tuple(state.flatten().tolist()))
        effective_sample_size = len(unique_states) / num_steps
        
        # Acceptance rate (for reject sampling methods)
        if num_steps > 1:
            changes = sum(
                (sampling_trajectory[i] != sampling_trajectory[i-1]).any().item()
                for i in range(1, num_steps)
            )
            acceptance_rate = changes / (num_steps - 1)
        else:
            acceptance_rate = 1.0
        
        # Tau-leaping efficiency
        if tau_values:
            avg_tau = np.mean(tau_values)
            tau_leaping_efficiency = avg_tau  # Higher tau = more efficient
        else:
            tau_leaping_efficiency = 1.0
        
        return {
            "effective_sample_size": effective_sample_size,
            "acceptance_rate": acceptance_rate,
            "tau_leaping_efficiency": tau_leaping_efficiency,
        }
    
    def compute_discrete_specific_metrics(
        self,
        generated_samples: Tensor,
        scores: Tensor,
        reference_samples: Optional[Tensor] = None,
    ) -> Dict[str, float]:
        """
        Compute metrics specific to discrete diffusion.
        
        Args:
            generated_samples: Generated token sequences [batch_size, seq_len]
            scores: Score predictions [batch_size, seq_len, vocab_size]
            reference_samples: Optional reference sequences
            
        Returns:
            Dictionary of discrete-specific metrics
        """
        batch_size, seq_len = generated_samples.shape
        
        # Vocabulary coverage
        unique_tokens = torch.unique(generated_samples)
        vocabulary_coverage = len(unique_tokens) / self.vocab_size
        
        # Update token frequency statistics
        if reference_samples is not None and self.track_rare_tokens:
            self._update_token_frequencies(reference_samples)
            rare_token_score_accuracy = self._compute_rare_token_score_accuracy(
                scores, reference_samples
            )
        else:
            rare_token_score_accuracy = 0.0
        
        # Position-wise entropy
        position_wise_entropy = {}
        for pos in range(min(seq_len, 10)):  # First 10 positions
            pos_tokens = generated_samples[:, pos]
            pos_probs = torch.bincount(pos_tokens, minlength=self.vocab_size).float()
            pos_probs = pos_probs / pos_probs.sum()
            entropy = -torch.sum(pos_probs * torch.log(pos_probs + 1e-8)).item()
            position_wise_entropy[pos] = entropy
        
        return {
            "vocabulary_coverage": vocabulary_coverage,
            "rare_token_score_accuracy": rare_token_score_accuracy,
            "position_wise_entropy": position_wise_entropy,
        }
    
    def compute_diffusion_path_metrics(
        self,
        forward_trajectory: List[Tensor],
        reverse_trajectory: List[Tensor],
        target_distribution: Optional[Tensor] = None,
    ) -> Dict[str, float]:
        """
        Compute metrics about the diffusion path quality.
        
        Args:
            forward_trajectory: Forward diffusion path
            reverse_trajectory: Reverse (sampling) path
            target_distribution: Optional target distribution
            
        Returns:
            Dictionary of path metrics
        """
        # Forward KL divergence (how well forward process matches theory)
        if target_distribution is not None:
            final_forward = forward_trajectory[-1]
            forward_dist = torch.bincount(
                final_forward.flatten(), minlength=self.vocab_size
            ).float()
            forward_dist = forward_dist / forward_dist.sum()
            forward_kl = F.kl_div(
                torch.log(forward_dist + 1e-8),
                target_distribution,
                reduction='sum'
            ).item()
        else:
            forward_kl = 0.0
        
        # Reverse KL divergence (how well sampling matches data)
        if len(reverse_trajectory) > 1:
            initial_reverse = reverse_trajectory[0]
            final_reverse = reverse_trajectory[-1]
            
            initial_dist = torch.bincount(
                initial_reverse.flatten(), minlength=self.vocab_size
            ).float()
            initial_dist = initial_dist / initial_dist.sum()
            
            final_dist = torch.bincount(
                final_reverse.flatten(), minlength=self.vocab_size
            ).float()
            final_dist = final_dist / final_dist.sum()
            
            reverse_kl = F.kl_div(
                torch.log(final_dist + 1e-8),
                initial_dist,
                reduction='sum'
            ).item()
        else:
            reverse_kl = 0.0
        
        # Path straightness (how direct is the denoising path)
        if len(reverse_trajectory) > 2:
            path_changes = []
            for i in range(1, len(reverse_trajectory)):
                changes = (reverse_trajectory[i] != reverse_trajectory[i-1]).float().mean()
                path_changes.append(changes.item())
            
            # Straighter paths have more consistent change rates
            path_straightness = 1.0 - np.std(path_changes) / (np.mean(path_changes) + 1e-8)
        else:
            path_straightness = 1.0
        
        return {
            "forward_kl_divergence": forward_kl,
            "reverse_kl_divergence": reverse_kl,
            "path_straightness": path_straightness,
        }
    
    def log_metrics(
        self,
        metrics: SEDDMetrics,
        step: int,
        log_artifacts: bool = True,
    ):
        """
        Log SEDD metrics to MLflow.
        
        Args:
            metrics: SEDDMetrics object
            step: Training step
            log_artifacts: Whether to log additional artifacts
        """
        # Log metrics
        metric_dict = metrics.to_dict()
        mlflow.log_metrics(metric_dict, step=step)
        
        # Log summary statistics
        if step % 1000 == 0:  # Every 1000 steps
            summary = {
                "sedd.avg_score_entropy": metrics.score_entropy,
                "sedd.avg_mixing_time": metrics.mixing_time_estimate,
                "sedd.avg_vocabulary_coverage": metrics.vocabulary_coverage,
            }
            mlflow.log_metrics(summary, step=step)
        
        # Log artifacts if requested
        if log_artifacts and step % 5000 == 0:  # Every 5000 steps
            self._log_sedd_artifacts(metrics, step)
    
    def _compute_score_entropy(self, scores: Tensor, true_ratios: Tensor) -> float:
        """Compute the score entropy loss value."""
        # L_SE = E[s(x,t)_y - r(y|x,t) * log(s(x,t)_y)]
        term1 = scores.mean()
        term2 = (true_ratios * torch.log(scores + 1e-8)).mean()
        score_entropy = (term1 - term2).item()
        return score_entropy
    
    def _estimate_stationary_distribution(
        self, transition_matrix: Tensor, num_iterations: int = 100
    ) -> Tensor:
        """Estimate stationary distribution using power method."""
        # Start with uniform distribution
        dist = torch.ones(self.vocab_size, device=transition_matrix.device) / self.vocab_size
        
        # Power iteration
        for _ in range(num_iterations):
            dist = torch.matmul(transition_matrix.T, dist)
            dist = dist / dist.sum()
        
        return dist
    
    def _estimate_mixing_time(self, transition_matrix: Tensor) -> float:
        """Estimate mixing time using spectral gap."""
        try:
            # Compute eigenvalues
            eigenvalues = torch.linalg.eigvals(transition_matrix).real
            
            # Sort by magnitude
            eigenvalues = torch.sort(torch.abs(eigenvalues), descending=True)[0]
            
            # Spectral gap is 1 - second largest eigenvalue
            if len(eigenvalues) > 1:
                spectral_gap = 1.0 - eigenvalues[1].item()
                # Mixing time is approximately 1/spectral_gap
                mixing_time = 1.0 / (spectral_gap + 1e-8)
            else:
                mixing_time = float('inf')
            
            return min(mixing_time, 1000.0)  # Cap at 1000
        except:
            return 0.0
    
    def _update_token_frequencies(self, samples: Tensor):
        """Update token frequency statistics."""
        tokens = samples.flatten()
        for token in tokens:
            self.token_counts[token] += 1
        self.total_tokens += len(tokens)
    
    def _compute_rare_token_score_accuracy(
        self, scores: Tensor, reference: Tensor
    ) -> float:
        """Compute score accuracy on rare tokens."""
        if self.total_tokens == 0:
            return 0.0
        
        # Identify rare tokens
        token_freqs = self.token_counts / self.total_tokens
        rare_tokens = torch.where(token_freqs < self.rare_token_threshold)[0]
        
        if len(rare_tokens) == 0:
            return 1.0
        
        # Mask for rare tokens in reference
        rare_mask = torch.zeros_like(reference, dtype=torch.bool)
        for token in rare_tokens:
            rare_mask |= (reference == token)
        
        if not rare_mask.any():
            return 1.0
        
        # Get scores for rare tokens
        rare_token_scores = scores[rare_mask]
        rare_token_targets = reference[rare_mask]
        
        # Compute accuracy (top-1)
        predictions = torch.argmax(rare_token_scores, dim=-1)
        accuracy = (predictions == rare_token_targets).float().mean().item()
        
        return accuracy
    
    def _log_sedd_artifacts(self, metrics: SEDDMetrics, step: int):
        """Log additional SEDD artifacts to MLflow."""
        import matplotlib.pyplot as plt
        import tempfile
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 1. Position-wise entropy
        positions = list(metrics.position_wise_entropy.keys())
        entropies = list(metrics.position_wise_entropy.values())
        axes[0, 0].bar(positions, entropies, color='blue', alpha=0.7)
        axes[0, 0].set_title('Position-wise Token Entropy')
        axes[0, 0].set_xlabel('Position')
        axes[0, 0].set_ylabel('Entropy')
        
        # 2. Score metrics over time (placeholder)
        axes[0, 1].plot([metrics.score_entropy], 'ro-', label='Score Entropy')
        axes[0, 1].plot([metrics.ratio_accuracy], 'go-', label='Ratio Accuracy')
        axes[0, 1].set_title('Score Network Performance')
        axes[0, 1].legend()
        
        # 3. Efficiency metrics
        eff_data = {
            'ESS': metrics.effective_sample_size,
            'Accept': metrics.acceptance_rate,
            'Tau-leap': metrics.tau_leaping_efficiency,
        }
        axes[1, 0].bar(eff_data.keys(), eff_data.values(), color=['red', 'green', 'blue'])
        axes[1, 0].set_title('Sampling Efficiency Metrics')
        axes[1, 0].set_ylim(0, 1.1)
        
        # 4. Diffusion path quality
        path_data = {
            'Forward KL': metrics.forward_kl_divergence,
            'Reverse KL': metrics.reverse_kl_divergence,
            'Straightness': metrics.path_straightness,
        }
        axes[1, 1].bar(path_data.keys(), path_data.values(), color=['orange', 'purple', 'brown'])
        axes[1, 1].set_title('Diffusion Path Quality')
        
        plt.tight_layout()
        
        # Save and log figure
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            plt.savefig(f.name, dpi=150, bbox_inches='tight')
            mlflow.log_artifact(f.name, f"sedd_metrics/step_{step}")
        
        plt.close()


def create_sedd_tracker(config: Dict) -> SEDDMLflowTracker:
    """Factory function to create SEDD MLflow tracker from config."""
    return SEDDMLflowTracker(
        vocab_size=config.get("vocab_size", 50257),
        num_timesteps=config.get("timesteps", 1000),
        track_rare_tokens=config.get("track_rare_tokens", True),
        rare_token_threshold=config.get("rare_token_threshold", 0.01),
        compute_mixing_time=config.get("compute_mixing_time", True),
    )