"""
Configurable Surprise Detection and Policy System

This module implements flexible surprise computation methods and adaptive policies
for determining what information should be stored in memory. Supports multiple
surprise detection methods, category-specific policies, and adaptive thresholds.
"""

from collections import deque
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config.mnemosyne_config import SurprisePolicyConfig, MnemosyneConfig


class RunningStatistics:
    """Track running statistics for adaptive threshold computation."""

    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        self.values = deque(maxlen=window_size)
        self.sum = 0.0
        self.sum_sq = 0.0
        self.count = 0

    def update(self, value: float):
        """Add new value and update statistics."""
        if isinstance(value, torch.Tensor):
            value = value.item()

        # Remove old value if at capacity
        if len(self.values) == self.window_size:
            old_val = self.values[0]
            self.sum -= old_val
            self.sum_sq -= old_val**2
            self.count -= 1

        # Add new value
        self.values.append(value)
        self.sum += value
        self.sum_sq += value**2
        self.count += 1

    @property
    def mean(self) -> float:
        """Get current mean."""
        return self.sum / max(self.count, 1)

    @property
    def std(self) -> float:
        """Get current standard deviation."""
        if self.count < 2:
            return 0.0
        variance = (self.sum_sq / self.count) - (self.mean**2)
        return np.sqrt(max(variance, 0))

    def get_percentile(self, percentile: float) -> float:
        """Get percentile value."""
        if not self.values:
            return 0.0
        sorted_values = sorted(self.values)
        idx = int(len(sorted_values) * percentile / 100)
        return sorted_values[min(idx, len(sorted_values) - 1)]


class SurpriseDetector(nn.Module):
    """
    Multi-method surprise detection system.

    Supports:
    - Gradient norm based surprise
    - Reconstruction error based surprise
    - Prediction error based surprise
    - Learned combination of methods
    """

    def __init__(self, config: MnemosyneConfig, policy_config: SurprisePolicyConfig):
        super().__init__()
        self.config = config
        self.policy_config = policy_config

        # Gradient norm computation
        self.gradient_proj = nn.Linear(config.model_dim, 1)

        # Reconstruction network for error-based surprise
        self.reconstruction_net = nn.Sequential(
            nn.Linear(config.model_dim, config.model_dim // 2),
            nn.ReLU(),
            nn.Linear(config.model_dim // 2, config.model_dim),
        )

        # Prediction network for next-token surprise
        self.prediction_net = nn.Sequential(
            nn.Linear(config.model_dim * 2, config.model_dim),
            nn.ReLU(),
            nn.Linear(config.model_dim, config.vocab_size),
        )

        # Learned combination network
        if policy_config.surprise_combination == "learned":
            self.surprise_combiner = nn.Sequential(
                nn.Linear(len(policy_config.surprise_methods), 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

        # Category detection network
        self.category_detector = nn.Sequential(
            nn.Linear(config.model_dim, 256),
            nn.ReLU(),
            nn.Linear(256, len(policy_config.category_policies)),
            nn.Softmax(dim=-1),
        )

    def compute_gradient_surprise(
        self, input_tensor: torch.Tensor, target: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute surprise based on gradient magnitude.

        This measures how much the input would change the model's parameters,
        indicating novelty.
        """
        # Enable gradient computation
        input_tensor.requires_grad_(True)

        # Forward through projection
        output = self.gradient_proj(input_tensor)

        # Compute loss (self-supervised if no target)
        if target is None:
            loss = F.mse_loss(output, torch.zeros_like(output))
        else:
            loss = F.mse_loss(output, target)

        # Compute gradients
        grads = torch.autograd.grad(loss, input_tensor, create_graph=True, retain_graph=True)[0]

        # Compute gradient norm as surprise
        surprise = torch.norm(grads, dim=-1)

        # Normalize to [0, 1]
        surprise = torch.sigmoid(surprise)

        return surprise

    def compute_reconstruction_surprise(
        self, input_tensor: torch.Tensor, memory_context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute surprise based on reconstruction error.

        High reconstruction error indicates the input is different from
        what the model expects based on memory.
        """
        # Reconstruct input
        reconstruction = self.reconstruction_net(input_tensor)

        # Compute reconstruction error
        error = F.mse_loss(reconstruction, input_tensor, reduction="none")
        surprise = error.mean(dim=-1)

        # Normalize to [0, 1]
        surprise = torch.sigmoid(surprise)

        return surprise

    def compute_prediction_surprise(
        self, current_input: torch.Tensor, next_input: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute surprise based on prediction error.

        Measures how unexpected the next token is given current context.
        """
        batch_size, seq_len, _ = current_input.shape

        if seq_len < 2:
            # Can't compute prediction surprise with single token
            return torch.zeros(batch_size, seq_len, device=current_input.device)

        # Create input pairs
        if next_input is None:
            # Self-supervised: predict next position in sequence
            context = current_input[:, :-1]
            targets = current_input[:, 1:]
        else:
            context = current_input
            targets = next_input

        # Predict next tokens
        context_pairs = torch.cat([context, context], dim=-1)  # Simple concatenation
        predictions = self.prediction_net(context_pairs)

        # Compute prediction error as surprise
        # Note: This is simplified - in practice you'd use actual token IDs
        target_ids = torch.argmax(targets, dim=-1)  # Pseudo token IDs
        surprise = F.cross_entropy(
            predictions.reshape(-1, predictions.shape[-1]), target_ids.reshape(-1), reduction="none"
        ).reshape(batch_size, -1)

        # Pad to match original sequence length
        if surprise.shape[1] < seq_len:
            padding = torch.zeros(batch_size, seq_len - surprise.shape[1], device=surprise.device)
            surprise = torch.cat([surprise, padding], dim=1)

        # Normalize
        surprise = torch.sigmoid(surprise)

        return surprise

    def forward(
        self,
        input_tensor: torch.Tensor,
        method: Optional[str] = None,
        memory_context: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute surprise using configured method(s).

        Returns:
            surprise_scores: [batch, seq_len] - Combined surprise scores
            method_scores: Dict of individual method scores for analysis
        """
        batch_size, seq_len, _ = input_tensor.shape
        method_scores = {}

        if method is not None:
            # Use specific method
            methods = [method]
        else:
            # Use all configured methods
            methods = self.policy_config.surprise_methods

        # Compute surprise for each method
        surprises = []
        for i, method in enumerate(methods):
            if method == "gradient_norm":
                score = self.compute_gradient_surprise(input_tensor)
            elif method == "reconstruction_error":
                score = self.compute_reconstruction_surprise(input_tensor, memory_context)
            elif method == "prediction_error":
                score = self.compute_prediction_surprise(input_tensor)
            else:
                raise ValueError(f"Unknown surprise method: {method}")

            method_scores[method] = score

            # Apply weight if using multiple methods
            if len(methods) > 1 and i < len(self.policy_config.surprise_weights):
                score = score * self.policy_config.surprise_weights[i]

            surprises.append(score)

        # Combine scores
        if len(surprises) == 1:
            combined_surprise = surprises[0]
        elif self.policy_config.surprise_combination == "weighted_average":
            combined_surprise = sum(surprises) / len(surprises)
        elif self.policy_config.surprise_combination == "max":
            combined_surprise = torch.stack(surprises).max(dim=0)[0]
        else:  # learned
            stacked = torch.stack(surprises, dim=-1)
            combined_surprise = self.surprise_combiner(stacked).squeeze(-1)

        return combined_surprise, method_scores

    def detect_category(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Detect the category of input for category-specific policies.

        Returns:
            category_probs: [batch, seq_len, num_categories]
        """
        return self.category_detector(input_tensor)


class AdaptiveSurprisePolicy:
    """
    Implements adaptive surprise policies with dynamic thresholds and
    category-specific handling.
    """

    def __init__(self, config: SurprisePolicyConfig):
        self.config = config
        self.statistics = self._initialize_statistics()
        self.threshold_history = deque(maxlen=100)

    def _initialize_statistics(self) -> Dict[str, RunningStatistics]:
        """Initialize running statistics for each category."""
        stats = {}
        for category in self.config.category_policies.keys():
            stats[category] = RunningStatistics(window_size=self.config.threshold_window_size)
        stats["global"] = RunningStatistics(window_size=self.config.threshold_window_size)
        return stats

    def update_statistics(
        self, surprise_scores: torch.Tensor, categories: Optional[torch.Tensor] = None
    ):
        """Update running statistics with new surprise scores."""
        # Update global statistics
        for score in surprise_scores.flatten():
            self.statistics["global"].update(score)

        # Update category-specific statistics if provided
        if categories is not None:
            batch_size, seq_len = surprise_scores.shape
            num_categories = categories.shape[-1]

            for b in range(batch_size):
                for s in range(seq_len):
                    # Get dominant category
                    cat_idx = categories[b, s].argmax()
                    cat_name = list(self.config.category_policies.keys())[cat_idx]

                    if cat_name in self.statistics:
                        self.statistics[cat_name].update(surprise_scores[b, s])

    def get_adaptive_thresholds(self, category: str = "global") -> Dict[str, float]:
        """Get current adaptive thresholds for a category."""
        if not self.config.adaptive_thresholds:
            # Return fixed thresholds
            if category in self.config.category_policies:
                return self.config.category_policies[category]
            else:
                return {"threshold_high": 0.8, "threshold_low": 0.3}

        # Get statistics for category
        stats = self.statistics.get(category, self.statistics["global"])

        # Compute adaptive thresholds based on percentiles
        high_threshold = stats.get_percentile(90)
        medium_threshold = stats.get_percentile(60)
        low_threshold = stats.get_percentile(30)

        # Apply momentum to smooth threshold changes
        if self.threshold_history:
            prev_thresholds = self.threshold_history[-1]
            momentum = self.config.threshold_momentum

            high_threshold = momentum * prev_thresholds["high"] + (1 - momentum) * high_threshold
            medium_threshold = (
                momentum * prev_thresholds["medium"] + (1 - momentum) * medium_threshold
            )
            low_threshold = momentum * prev_thresholds["low"] + (1 - momentum) * low_threshold

        thresholds = {
            "threshold_high": high_threshold,
            "threshold_medium": medium_threshold,
            "threshold_low": low_threshold,
        }

        # Store in history
        self.threshold_history.append(
            {"high": high_threshold, "medium": medium_threshold, "low": low_threshold}
        )

        return thresholds

    def compute_storage_priority(
        self, surprise_scores: torch.Tensor, categories: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute storage priority based on surprise and category.

        Returns:
            priorities: [batch, seq_len] - Storage priority scores
        """
        batch_size, seq_len = surprise_scores.shape
        priorities = torch.zeros_like(surprise_scores)

        for b in range(batch_size):
            for s in range(seq_len):
                surprise = surprise_scores[b, s].item()

                # Determine category
                if categories is not None:
                    cat_idx = categories[b, s].argmax()
                    cat_name = list(self.config.category_policies.keys())[cat_idx]
                    cat_policy = self.config.category_policies.get(
                        cat_name, self.config.category_policies["general"]
                    )
                else:
                    cat_policy = self.config.category_policies["general"]

                # Get thresholds
                thresholds = self.get_adaptive_thresholds(
                    cat_name if categories is not None else "global"
                )

                # Compute priority based on surprise level
                if surprise > thresholds["threshold_high"]:
                    # High surprise - high priority
                    base_priority = self.config.high_surprise_allocation
                elif surprise > thresholds["threshold_medium"]:
                    # Medium surprise - medium priority
                    base_priority = self.config.medium_surprise_allocation
                else:
                    # Low surprise - low priority
                    base_priority = self.config.low_surprise_allocation

                # Apply category-specific storage priority modifier
                priority = base_priority * cat_policy["storage_priority"]

                # Apply importance sampling if enabled
                if self.config.use_importance_sampling:
                    # Boost priority for very high surprise
                    importance = torch.exp(
                        (surprise - thresholds["threshold_high"])
                        / self.config.importance_temperature
                    )
                    priority = priority * torch.clamp(importance, 0.5, 2.0)

                priorities[b, s] = priority

        return priorities

    def get_decay_rate(self, surprise_level: str, category: str = "general") -> float:
        """Get decay rate for a given surprise level and category."""
        # Base decay rate
        base_decay = self.config.decay_rates.get(f"{surprise_level}_surprise", 0.95)

        # Category-specific modifier
        if category in self.config.category_policies:
            cat_decay = self.config.category_policies[category].get("decay_rate", 1.0)
            return base_decay * cat_decay

        return base_decay

    def should_store(
        self, surprise_score: float, category: str = "general", current_usage: float = 0.0
    ) -> bool:
        """
        Determine if information should be stored based on surprise and policy.
        """
        thresholds = self.get_adaptive_thresholds(category)

        # Always store high surprise
        if surprise_score > thresholds["threshold_high"]:
            return True

        # Store medium surprise based on available capacity
        if surprise_score > thresholds["threshold_medium"]:
            # More selective as memory fills up
            capacity_factor = 1.0 - current_usage
            return np.random.random() < capacity_factor

        # Store low surprise only if plenty of space
        if surprise_score > thresholds["threshold_low"]:
            return current_usage < 0.5 and np.random.random() < 0.3

        return False


class MemoryAllocationStrategy:
    """
    Manages memory allocation based on surprise levels and policies.
    """

    def __init__(self, config: SurprisePolicyConfig, memory_capacity: int):
        self.config = config
        self.memory_capacity = memory_capacity

        # Pre-compute allocation buckets
        self.high_surprise_slots = int(memory_capacity * config.high_surprise_allocation)
        self.medium_surprise_slots = int(memory_capacity * config.medium_surprise_allocation)
        self.low_surprise_slots = (
            memory_capacity - self.high_surprise_slots - self.medium_surprise_slots
        )

        # Track current allocations
        self.allocations = {"high": 0, "medium": 0, "low": 0}

    def get_available_slot(self, surprise_level: str) -> Optional[int]:
        """Get available memory slot for given surprise level."""
        if surprise_level == "high":
            if self.allocations["high"] < self.high_surprise_slots:
                slot = self.allocations["high"]
                self.allocations["high"] += 1
                return slot

        elif surprise_level == "medium":
            if self.allocations["medium"] < self.medium_surprise_slots:
                slot = self.high_surprise_slots + self.allocations["medium"]
                self.allocations["medium"] += 1
                return slot

        elif surprise_level == "low":
            if self.allocations["low"] < self.low_surprise_slots:
                slot = (
                    self.high_surprise_slots + self.medium_surprise_slots + self.allocations["low"]
                )
                self.allocations["low"] += 1
                return slot

        # No available slot in designated area - try overflow
        return self._get_overflow_slot(surprise_level)

    def _get_overflow_slot(self, surprise_level: str) -> Optional[int]:
        """Handle overflow when designated area is full."""
        if self.config.allocation_strategy == "adaptive":
            # High surprise can overflow to medium/low areas
            if surprise_level == "high":
                # Try medium area
                if self.allocations["medium"] < self.medium_surprise_slots:
                    return self.get_available_slot("medium")
                # Try low area
                if self.allocations["low"] < self.low_surprise_slots:
                    return self.get_available_slot("low")

        return None

    def reset_allocations(self):
        """Reset allocation counters."""
        self.allocations = {"high": 0, "medium": 0, "low": 0}


if __name__ == "__main__":
    # Test surprise detection
    from ..config.mnemosyne_config import SurprisePolicyConfig, MnemosyneConfig

    config = MnemosyneConfig(model_dim=768, vocab_size=50000)
    policy_config = SurprisePolicyConfig()

    # Create surprise detector
    detector = SurpriseDetector(config, policy_config)

    # Test input
    batch_size = 2
    seq_len = 100
    input_tensor = torch.randn(batch_size, seq_len, config.model_dim)

    # Compute surprise
    surprise_scores, method_scores = detector(input_tensor)
    print(f"Combined surprise shape: {surprise_scores.shape}")
    print(f"Mean surprise: {surprise_scores.mean():.3f}")

    # Detect categories
    categories = detector.detect_category(input_tensor)
    print(f"Category probabilities shape: {categories.shape}")

    # Test adaptive policy
    policy = AdaptiveSurprisePolicy(policy_config)

    # Update statistics
    policy.update_statistics(surprise_scores, categories)

    # Get adaptive thresholds
    thresholds = policy.get_adaptive_thresholds()
    print(f"Adaptive thresholds: {thresholds}")

    # Compute storage priorities
    priorities = policy.compute_storage_priority(surprise_scores, categories)
    print(f"Storage priorities shape: {priorities.shape}")
    print(f"Mean priority: {priorities.mean():.3f}")

    # Test memory allocation
    allocator = MemoryAllocationStrategy(policy_config, memory_capacity=1000)

    # Try allocating some slots
    for level in ["high", "high", "medium", "low"]:
        slot = allocator.get_available_slot(level)
        print(f"Allocated slot for {level} surprise: {slot}")
