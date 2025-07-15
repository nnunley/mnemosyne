"""
Sampling Quality Metrics for SEDD Models

Integrates with MLflow (and optionally TensorBoard) to track sampling-specific metrics
for discrete diffusion models. Includes metrics for:
- Sampling fidelity and diversity
- Denoising quality per timestep
- Sampling efficiency
- Token distribution analysis
- Generation coherence
"""

import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import seaborn as sns

    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False
    sns = None

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None


@dataclass
class SamplingMetrics:
    """Container for sampling-specific metrics."""

    # Denoising metrics
    denoising_accuracy: float
    denoising_perplexity: float
    timestep_accuracies: Dict[int, float]

    # Sampling quality
    sampling_fidelity: float
    sampling_diversity: float
    self_consistency: float

    # Token distribution
    token_entropy: float
    token_coverage: float
    rare_token_accuracy: float

    # Efficiency metrics
    sampling_time_ms: float
    tokens_per_second: float
    effective_sample_rate: float

    # Coherence metrics
    repetition_penalty: float
    sequence_coherence: float
    position_accuracy: Dict[int, float]

    # Optional advanced metrics
    mauve_score: Optional[float] = None
    frechet_distance: Optional[float] = None

    def to_dict(self) -> Dict[str, float]:
        """Convert to flat dictionary for logging."""
        metrics = {
            "sampling.denoising_accuracy": self.denoising_accuracy,
            "sampling.denoising_perplexity": self.denoising_perplexity,
            "sampling.fidelity": self.sampling_fidelity,
            "sampling.diversity": self.sampling_diversity,
            "sampling.self_consistency": self.self_consistency,
            "sampling.token_entropy": self.token_entropy,
            "sampling.token_coverage": self.token_coverage,
            "sampling.rare_token_accuracy": self.rare_token_accuracy,
            "sampling.time_ms": self.sampling_time_ms,
            "sampling.tokens_per_second": self.tokens_per_second,
            "sampling.effective_sample_rate": self.effective_sample_rate,
            "sampling.repetition_penalty": self.repetition_penalty,
            "sampling.sequence_coherence": self.sequence_coherence,
        }

        # Add timestep accuracies
        for t, acc in self.timestep_accuracies.items():
            metrics[f"sampling.timestep_{t}_accuracy"] = acc

        # Add position accuracies
        for pos, acc in self.position_accuracy.items():
            metrics[f"sampling.position_{pos}_accuracy"] = acc

        # Optional metrics
        if self.mauve_score is not None:
            metrics["sampling.mauve_score"] = self.mauve_score
        if self.frechet_distance is not None:
            metrics["sampling.frechet_distance"] = self.frechet_distance

        return metrics


class SamplingQualityTracker:
    """
    Tracks sampling quality metrics for SEDD models with MLflow/TensorBoard integration.
    """

    def __init__(
        self,
        vocab_size: int,
        num_timesteps: int,
        use_mlflow: bool = True,
        use_tensorboard: bool = False,
        tensorboard_logdir: Optional[str] = None,
        rare_token_threshold: float = 0.01,
    ):
        """
        Initialize sampling quality tracker.

        Args:
            vocab_size: Size of vocabulary
            num_timesteps: Number of diffusion timesteps
            use_mlflow: Whether to log to MLflow
            use_tensorboard: Whether to log to TensorBoard
            tensorboard_logdir: TensorBoard log directory
            rare_token_threshold: Threshold for rare token classification
        """
        self.vocab_size = vocab_size
        self.num_timesteps = num_timesteps
        self.use_mlflow = use_mlflow
        self.use_tensorboard = use_tensorboard and TENSORBOARD_AVAILABLE
        self.rare_token_threshold = rare_token_threshold

        # TensorBoard writer
        if self.use_tensorboard and tensorboard_logdir:
            self.tb_writer = SummaryWriter(tensorboard_logdir)
        else:
            self.tb_writer = None

        # Token frequency tracking for rare token analysis
        self.token_counts = Counter()
        self.total_tokens = 0

    def compute_sampling_metrics(
        self,
        generated_samples: Tensor,
        reference_samples: Optional[Tensor] = None,
        sampling_trajectory: Optional[List[Tensor]] = None,
        sampling_time: Optional[float] = None,
    ) -> SamplingMetrics:
        """
        Compute comprehensive sampling metrics.

        Args:
            generated_samples: Generated token sequences [batch_size, seq_len]
            reference_samples: Optional reference sequences for fidelity
            sampling_trajectory: Optional list of intermediate states
            sampling_time: Time taken to generate samples (seconds)

        Returns:
            SamplingMetrics object with computed metrics
        """
        batch_size, seq_len = generated_samples.shape
        device = generated_samples.device

        # Denoising metrics from trajectory
        if sampling_trajectory:
            denoising_accuracy, timestep_accuracies = self._compute_denoising_metrics(
                sampling_trajectory, generated_samples
            )
            denoising_perplexity = self._compute_denoising_perplexity(sampling_trajectory)
        else:
            denoising_accuracy = 0.0
            denoising_perplexity = float("inf")
            timestep_accuracies = {}

        # Sampling quality metrics
        if reference_samples is not None:
            sampling_fidelity = self._compute_sampling_fidelity(
                generated_samples, reference_samples
            )
        else:
            sampling_fidelity = 0.0

        sampling_diversity = self._compute_sampling_diversity(generated_samples)
        self_consistency = self._compute_self_consistency(generated_samples)

        # Token distribution metrics
        token_entropy = self._compute_token_entropy(generated_samples)
        token_coverage = self._compute_token_coverage(generated_samples)
        rare_token_accuracy = self._compute_rare_token_accuracy(
            generated_samples, reference_samples
        )

        # Efficiency metrics
        if sampling_time:
            sampling_time_ms = sampling_time * 1000
            tokens_per_second = (batch_size * seq_len) / sampling_time
            effective_sample_rate = batch_size / sampling_time
        else:
            sampling_time_ms = 0.0
            tokens_per_second = 0.0
            effective_sample_rate = 0.0

        # Coherence metrics
        repetition_penalty = self._compute_repetition_penalty(generated_samples)
        sequence_coherence = self._compute_sequence_coherence(generated_samples)
        position_accuracy = self._compute_position_accuracy(generated_samples, reference_samples)

        return SamplingMetrics(
            denoising_accuracy=denoising_accuracy,
            denoising_perplexity=denoising_perplexity,
            timestep_accuracies=timestep_accuracies,
            sampling_fidelity=sampling_fidelity,
            sampling_diversity=sampling_diversity,
            self_consistency=self_consistency,
            token_entropy=token_entropy,
            token_coverage=token_coverage,
            rare_token_accuracy=rare_token_accuracy,
            sampling_time_ms=sampling_time_ms,
            tokens_per_second=tokens_per_second,
            effective_sample_rate=effective_sample_rate,
            repetition_penalty=repetition_penalty,
            sequence_coherence=sequence_coherence,
            position_accuracy=position_accuracy,
        )

    def _compute_denoising_metrics(
        self, trajectory: List[Tensor], final_samples: Tensor
    ) -> Tuple[float, Dict[int, float]]:
        """Compute denoising accuracy across timesteps."""
        timestep_accuracies = {}

        # Track improvement at each timestep
        for t in range(len(trajectory) - 1):
            current = trajectory[t]
            next_state = trajectory[t + 1]

            # Measure how much closer we got to final samples
            current_dist = (current != final_samples).float().mean()
            next_dist = (next_state != final_samples).float().mean()
            improvement = (current_dist - next_dist) / (current_dist + 1e-8)

            timestep_accuracies[t] = improvement.item()

        # Overall denoising accuracy
        initial_accuracy = (trajectory[0] == final_samples).float().mean()
        final_accuracy = (trajectory[-1] == final_samples).float().mean()
        denoising_accuracy = final_accuracy.item()

        return denoising_accuracy, timestep_accuracies

    def _compute_denoising_perplexity(self, trajectory: List[Tensor]) -> float:
        """Compute perplexity of denoising process."""
        # Measure entropy reduction through denoising
        entropies = []

        for state in trajectory:
            # Compute token distribution entropy
            token_counts = torch.bincount(state.flatten(), minlength=self.vocab_size).float()
            token_probs = token_counts / token_counts.sum()
            entropy = -torch.sum(token_probs * torch.log(token_probs + 1e-8))
            entropies.append(entropy.item())

        # Perplexity based on final entropy
        final_perplexity = torch.exp(torch.tensor(entropies[-1])).item()
        return final_perplexity

    def _compute_sampling_fidelity(self, generated: Tensor, reference: Tensor) -> float:
        """Compute fidelity between generated and reference samples."""
        # Token-level accuracy
        token_accuracy = (generated == reference).float().mean()

        # Sequence-level BLEU-like score
        sequence_scores = []
        for i in range(generated.shape[0]):
            gen_seq = generated[i].tolist()
            ref_seq = reference[i].tolist()

            # Simple n-gram overlap
            gen_ngrams = set(zip(gen_seq[:-1], gen_seq[1:]))
            ref_ngrams = set(zip(ref_seq[:-1], ref_seq[1:]))

            if ref_ngrams:
                overlap = len(gen_ngrams & ref_ngrams) / len(ref_ngrams)
                sequence_scores.append(overlap)

        avg_sequence_score = np.mean(sequence_scores) if sequence_scores else 0.0

        # Combined fidelity score
        fidelity = 0.7 * token_accuracy.item() + 0.3 * avg_sequence_score
        return fidelity

    def _compute_sampling_diversity(self, samples: Tensor) -> float:
        """Compute diversity of generated samples."""
        batch_size = samples.shape[0]

        # Pairwise distances between samples
        distances = []
        for i in range(batch_size):
            for j in range(i + 1, batch_size):
                # Hamming distance normalized by length
                dist = (samples[i] != samples[j]).float().mean()
                distances.append(dist.item())

        # Average normalized distance
        diversity = np.mean(distances) if distances else 0.0
        return diversity

    def _compute_self_consistency(self, samples: Tensor) -> float:
        """Compute self-consistency of samples."""
        # Check for internal consistency patterns
        consistency_scores = []

        for sample in samples:
            # Count unique tokens
            unique_ratio = len(torch.unique(sample)) / len(sample)

            # Check for repeated patterns
            bigrams = [(sample[i].item(), sample[i + 1].item()) for i in range(len(sample) - 1)]
            bigram_counts = Counter(bigrams)

            # Penalize excessive repetition
            max_bigram_freq = max(bigram_counts.values()) if bigram_counts else 1
            repetition_penalty = min(1.0, 2.0 / max_bigram_freq)

            consistency = unique_ratio * repetition_penalty
            consistency_scores.append(consistency)

        return np.mean(consistency_scores)

    def _compute_token_entropy(self, samples: Tensor) -> float:
        """Compute entropy of token distribution."""
        # Flatten all samples
        all_tokens = samples.flatten()

        # Count token frequencies
        token_counts = torch.bincount(all_tokens, minlength=self.vocab_size).float()
        token_probs = token_counts / token_counts.sum()

        # Compute entropy
        entropy = -torch.sum(token_probs * torch.log(token_probs + 1e-8))

        # Normalize by max entropy
        max_entropy = torch.log(torch.tensor(self.vocab_size, dtype=torch.float32))
        normalized_entropy = entropy / max_entropy

        return normalized_entropy.item()

    def _compute_token_coverage(self, samples: Tensor) -> float:
        """Compute coverage of vocabulary in samples."""
        unique_tokens = torch.unique(samples)
        coverage = len(unique_tokens) / self.vocab_size
        return coverage

    def _compute_rare_token_accuracy(self, generated: Tensor, reference: Optional[Tensor]) -> float:
        """Compute accuracy on rare tokens."""
        if reference is None:
            return 0.0

        # Update token counts
        ref_tokens = reference.flatten().tolist()
        self.token_counts.update(ref_tokens)
        self.total_tokens += len(ref_tokens)

        # Identify rare tokens
        rare_tokens = set()
        for token, count in self.token_counts.items():
            if count / self.total_tokens < self.rare_token_threshold:
                rare_tokens.add(token)

        if not rare_tokens:
            return 1.0

        # Compute accuracy on rare tokens
        rare_mask = torch.zeros_like(reference, dtype=torch.bool)
        for token in rare_tokens:
            rare_mask |= reference == token

        if rare_mask.sum() == 0:
            return 1.0

        rare_accuracy = (generated[rare_mask] == reference[rare_mask]).float().mean()
        return rare_accuracy.item()

    def _compute_repetition_penalty(self, samples: Tensor) -> float:
        """Compute penalty for repetitive patterns."""
        repetition_scores = []

        for sample in samples:
            # Check for repeated tokens
            token_counts = Counter(sample.tolist())
            max_count = max(token_counts.values())

            # Check for repeated n-grams
            trigrams = [tuple(sample[i : i + 3].tolist()) for i in range(len(sample) - 2)]
            trigram_counts = Counter(trigrams)
            max_trigram = max(trigram_counts.values()) if trigram_counts else 1

            # Combined repetition score (lower is better)
            repetition = (max_count / len(sample)) + (max_trigram / len(trigrams))
            repetition_scores.append(repetition)

        # Convert to penalty (0 = highly repetitive, 1 = no repetition)
        avg_repetition = np.mean(repetition_scores)
        penalty = max(0, 1 - (avg_repetition - 0.1) / 0.9)
        return penalty

    def _compute_sequence_coherence(self, samples: Tensor) -> float:
        """Compute sequence coherence score."""
        coherence_scores = []

        for sample in samples:
            # Simple coherence based on local patterns
            coherence = 1.0

            # Check for abrupt token changes
            diffs = torch.abs(sample[1:] - sample[:-1])
            avg_diff = diffs.float().mean()

            # Normalize by vocabulary size
            normalized_diff = avg_diff / self.vocab_size
            coherence *= 1 - normalized_diff

            coherence_scores.append(coherence.item())

        return np.mean(coherence_scores)

    def _compute_position_accuracy(
        self, generated: Tensor, reference: Optional[Tensor]
    ) -> Dict[int, float]:
        """Compute position-wise accuracy."""
        if reference is None:
            return {}

        position_accuracy = {}
        seq_len = generated.shape[1]

        for pos in range(seq_len):
            pos_accuracy = (generated[:, pos] == reference[:, pos]).float().mean()
            position_accuracy[pos] = pos_accuracy.item()

        return position_accuracy

    def log_metrics(
        self,
        metrics: SamplingMetrics,
        step: int,
        additional_metrics: Optional[Dict[str, float]] = None,
    ):
        """Log metrics to MLflow and/or TensorBoard."""
        metric_dict = metrics.to_dict()

        # Add additional metrics if provided
        if additional_metrics:
            metric_dict.update(additional_metrics)

        # Log to MLflow
        if self.use_mlflow:
            try:
                mlflow.log_metrics(metric_dict, step=step)
            except Exception as e:
                print(f"Warning: Could not log to MLflow: {e}")

        # Log to TensorBoard
        if self.use_tensorboard and self.tb_writer:
            for key, value in metric_dict.items():
                self.tb_writer.add_scalar(key, value, step)

    def create_sampling_visualization(
        self,
        metrics: SamplingMetrics,
        save_path: Optional[str] = None,
        log_to_mlflow: bool = True,
        step: Optional[int] = None,
    ) -> plt.Figure:
        """Create comprehensive sampling visualization."""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        # 1. Timestep accuracy progression
        if metrics.timestep_accuracies:
            timesteps = sorted(metrics.timestep_accuracies.keys())
            accuracies = [metrics.timestep_accuracies[t] for t in timesteps]
            axes[0].plot(timesteps, accuracies, "b-o")
            axes[0].set_title("Denoising Progress")
            axes[0].set_xlabel("Timestep")
            axes[0].set_ylabel("Improvement")
            axes[0].grid(True)
        else:
            axes[0].text(0.5, 0.5, "No timestep data", ha="center", va="center")
            axes[0].set_title("Denoising Progress")

        # 2. Position accuracy heatmap
        if metrics.position_accuracy:
            positions = sorted(metrics.position_accuracy.keys())
            accuracies = [metrics.position_accuracy[p] for p in positions]
            axes[1].bar(positions, accuracies, color="green", alpha=0.7)
            axes[1].set_title("Position-wise Accuracy")
            axes[1].set_xlabel("Position")
            axes[1].set_ylabel("Accuracy")
            axes[1].set_ylim(0, 1)
        else:
            axes[1].text(0.5, 0.5, "No position data", ha="center", va="center")
            axes[1].set_title("Position-wise Accuracy")

        # 3. Quality metrics radar chart
        quality_metrics = {
            "Fidelity": metrics.sampling_fidelity,
            "Diversity": metrics.sampling_diversity,
            "Consistency": metrics.self_consistency,
            "Coverage": metrics.token_coverage,
            "Coherence": metrics.sequence_coherence,
            "Non-repetitive": metrics.repetition_penalty,
        }

        angles = np.linspace(0, 2 * np.pi, len(quality_metrics), endpoint=False)
        values = list(quality_metrics.values())
        values += values[:1]  # Complete the circle
        angles = np.concatenate([angles, [angles[0]]])

        axes[2].plot(angles, values, "o-", linewidth=2)
        axes[2].fill(angles, values, alpha=0.25)
        axes[2].set_xticks(angles[:-1])
        axes[2].set_xticklabels(quality_metrics.keys())
        axes[2].set_ylim(0, 1)
        axes[2].set_title("Sampling Quality Metrics")
        axes[2].grid(True)

        # 4. Token distribution entropy
        axes[3].bar(
            ["Token Entropy", "Max Entropy"],
            [metrics.token_entropy, 1.0],
            color=["blue", "lightgray"],
        )
        axes[3].set_title("Token Distribution Entropy")
        axes[3].set_ylabel("Normalized Entropy")
        axes[3].set_ylim(0, 1.1)

        # 5. Efficiency metrics
        efficiency_data = {
            "Time (ms)": metrics.sampling_time_ms,
            "Tokens/sec": metrics.tokens_per_second / 1000,  # Scale for visibility
            "Samples/sec": metrics.effective_sample_rate * 10,  # Scale for visibility
        }
        axes[4].bar(
            efficiency_data.keys(), efficiency_data.values(), color=["red", "orange", "yellow"]
        )
        axes[4].set_title("Sampling Efficiency")
        axes[4].set_ylabel("Scaled Values")

        # 6. Summary statistics
        summary_text = f"""
Sampling Quality Summary
========================
Denoising Accuracy: {metrics.denoising_accuracy:.3f}
Denoising Perplexity: {metrics.denoising_perplexity:.1f}
Fidelity Score: {metrics.sampling_fidelity:.3f}
Diversity Score: {metrics.sampling_diversity:.3f}
Token Coverage: {metrics.token_coverage:.1%}
Rare Token Acc: {metrics.rare_token_accuracy:.3f}
Sampling Speed: {metrics.tokens_per_second:.0f} tok/s
        """
        axes[5].text(
            0.1, 0.5, summary_text, fontsize=10, verticalalignment="center", fontfamily="monospace"
        )
        axes[5].axis("off")
        axes[5].set_title("Summary")

        plt.tight_layout()

        # Save or log figure
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        if log_to_mlflow and self.use_mlflow:
            try:
                mlflow.log_figure(fig, f"sampling_quality_step_{step}.png")
            except Exception as e:
                print(f"Warning: Could not log figure to MLflow: {e}")

        return fig

    def close(self):
        """Close TensorBoard writer if active."""
        if self.tb_writer:
            self.tb_writer.close()


def create_sampling_tracker(
    config: Dict,
    use_mlflow: bool = True,
    use_tensorboard: bool = False,
) -> SamplingQualityTracker:
    """Factory function to create sampling quality tracker from config."""
    return SamplingQualityTracker(
        vocab_size=config.get("vocab_size", 50257),
        num_timesteps=config.get("timesteps", 1000),
        use_mlflow=use_mlflow,
        use_tensorboard=use_tensorboard,
        tensorboard_logdir=config.get("tensorboard_logdir"),
        rare_token_threshold=config.get("rare_token_threshold", 0.01),
    )
