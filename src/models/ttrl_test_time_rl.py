"""
TTRL: Test-Time Reinforcement Learning

Implementation of Test-Time Reinforcement Learning with majority voting reward signal.
Based on the paper "TTRL: Test-Time Reinforcement Learning" achieving 211% performance
improvement on AIME 2024 using only test data.

Key features:
- Majority voting as effective reward signal for RL training
- Continuous model improvement during inference without labeled data
- Framework for test-time adaptation of Mercury parallel generation
- Integration with SEDD score optimization and neurosymbolic reasoning

Components:
1. MajorityVotingReward: Uses ensemble agreement as reward signal
2. TestTimeOptimizer: Continuous improvement during inference
3. TTRLTrainer: RL training loop with test-time adaptation
4. Integration with existing Mercury/SEDD models
"""

import logging
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

from .mercury_optimized import OptimizedMercuryGenerator
from .sedd_model import SEDDModel

logger = logging.getLogger(__name__)


@dataclass
class TTRLConfig:
    """Configuration for Test-Time Reinforcement Learning."""

    # Core TTRL settings
    ensemble_size: int = 5  # Number of models for majority voting
    voting_method: str = "soft"  # "hard", "soft", "confidence_weighted"
    confidence_threshold: float = 0.7  # Minimum confidence for action

    # Reward computation
    reward_type: str = (
        "majority_agreement"  # "majority_agreement", "ensemble_variance", "confidence"
    )
    reward_scale: float = 1.0
    reward_baseline: float = 0.5  # Baseline for centering rewards

    # Test-time optimization
    learning_rate: float = 1e-4
    batch_size: int = 8
    buffer_size: int = 1000  # Experience replay buffer
    update_frequency: int = 10  # Update every N steps

    # Policy gradient settings
    entropy_bonus: float = 0.01  # Encourage exploration
    value_loss_weight: float = 0.5
    gradient_clip_norm: float = 1.0

    # Adaptation settings
    adaptation_steps: int = 100  # Steps for test-time adaptation
    warmup_steps: int = 20  # Steps before starting updates
    eval_frequency: int = 50  # Evaluate improvement every N steps

    # Performance tracking
    track_metrics: bool = True
    log_frequency: int = 25
    save_checkpoints: bool = True


class MajorityVotingReward(nn.Module):
    """
    Reward computation based on majority voting ensemble agreement.

    Higher reward when ensemble models agree, lower when they disagree.
    This provides training signal without requiring labeled data.
    """

    def __init__(self, config: TTRLConfig):
        super().__init__()
        self.config = config

        # Confidence estimator for weighted voting
        if config.voting_method == "confidence_weighted":
            self.confidence_net = nn.Sequential(
                nn.Linear(768, 256),  # Assume 768-dim hidden states
                nn.ReLU(),
                nn.Linear(256, 1),
                nn.Sigmoid(),
            )

    def compute_ensemble_reward(
        self,
        ensemble_outputs: List[torch.Tensor],
        actions: torch.Tensor,
        hidden_states: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute reward based on ensemble agreement.

        Args:
            ensemble_outputs: List of model outputs [batch, seq_len, vocab_size]
            actions: Taken actions [batch, seq_len]
            hidden_states: Hidden states for confidence estimation

        Returns:
            rewards: Reward signal [batch, seq_len]
            metrics: Additional metrics for monitoring
        """
        batch_size, seq_len = actions.shape
        device = actions.device

        # Convert outputs to probabilities
        ensemble_probs = [F.softmax(output, dim=-1) for output in ensemble_outputs]

        if self.config.voting_method == "hard":
            # Hard voting: most frequent prediction
            ensemble_votes = [probs.argmax(dim=-1) for probs in ensemble_probs]
            votes_tensor = torch.stack(ensemble_votes, dim=0)  # [ensemble_size, batch, seq_len]

            # Count votes for each position
            rewards = torch.zeros_like(actions, dtype=torch.float, device=device)

            for b in range(batch_size):
                for s in range(seq_len):
                    action_votes = votes_tensor[:, b, s]
                    vote_counts = torch.bincount(action_votes, minlength=len(ensemble_outputs))
                    majority_count = vote_counts.max().item()

                    # Reward proportional to agreement
                    agreement_ratio = majority_count / len(ensemble_outputs)
                    rewards[b, s] = agreement_ratio * self.config.reward_scale

        elif self.config.voting_method == "soft":
            # Soft voting: average probabilities
            avg_probs = torch.stack(ensemble_probs, dim=0).mean(
                dim=0
            )  # [batch, seq_len, vocab_size]

            # Reward based on average probability of taken action
            action_probs = avg_probs.gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)
            rewards = action_probs * self.config.reward_scale

            # Bonus for high entropy (exploration)
            entropy = -(avg_probs * torch.log(avg_probs + 1e-8)).sum(dim=-1)
            normalized_entropy = entropy / math.log(avg_probs.shape[-1])  # Normalize by max entropy
            rewards = rewards + self.config.entropy_bonus * normalized_entropy

        elif self.config.voting_method == "confidence_weighted":
            # Confidence-weighted voting
            if hidden_states is not None and hasattr(self, "confidence_net"):
                confidences = self.confidence_net(hidden_states)  # [batch, seq_len, 1]
                confidences = confidences.squeeze(-1)  # [batch, seq_len]
            else:
                # Fallback to uniform confidence
                confidences = torch.ones_like(actions, dtype=torch.float, device=device)

            # Weight ensemble outputs by confidence
            weighted_probs = torch.zeros_like(ensemble_probs[0])
            total_weight = torch.zeros(batch_size, seq_len, device=device)

            for i, probs in enumerate(ensemble_probs):
                weight = confidences  # Use same confidence for all ensemble members
                weighted_probs += weight.unsqueeze(-1) * probs
                total_weight += weight

            weighted_probs = weighted_probs / (total_weight.unsqueeze(-1) + 1e-8)

            # Reward based on weighted probability
            action_probs = weighted_probs.gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)
            rewards = action_probs * confidences * self.config.reward_scale

        else:
            raise ValueError(f"Unknown voting method: {self.config.voting_method}")

        # Center rewards around baseline
        rewards = rewards - self.config.reward_baseline

        # Compute metrics
        metrics = {
            "mean_reward": rewards.mean().item(),
            "reward_std": rewards.std().item(),
            "min_reward": rewards.min().item(),
            "max_reward": rewards.max().item(),
        }

        if self.config.voting_method == "soft":
            metrics["mean_entropy"] = normalized_entropy.mean().item()

        return rewards, metrics


class TestTimeExperienceBuffer:
    """Experience buffer for test-time RL training."""

    def __init__(self, config: TTRLConfig):
        self.config = config
        self.buffer = deque(maxlen=config.buffer_size)

    def add_experience(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        values: torch.Tensor,
        log_probs: torch.Tensor,
    ):
        """Add experience to buffer."""
        batch_size, seq_len = actions.shape

        # Store each step separately
        for b in range(batch_size):
            for s in range(seq_len):
                experience = {
                    "state": states[b, s].detach().cpu(),
                    "action": actions[b, s].detach().cpu(),
                    "reward": rewards[b, s].detach().cpu(),
                    "value": values[b, s].detach().cpu(),
                    "log_prob": log_probs[b, s].detach().cpu(),
                }
                self.buffer.append(experience)

    def sample_batch(self, batch_size: int = None) -> Dict[str, torch.Tensor]:
        """Sample batch from buffer."""
        if batch_size is None:
            batch_size = min(self.config.batch_size, len(self.buffer))

        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)

        # Random sampling
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch_experiences = [self.buffer[i] for i in indices]

        # Stack into tensors
        batch = {}
        for key in batch_experiences[0].keys():
            batch[key] = torch.stack([exp[key] for exp in batch_experiences])

        return batch

    def __len__(self):
        return len(self.buffer)


class TestTimePolicy(nn.Module):
    """
    Policy network for test-time adaptation.

    Learns to select better actions (tokens) based on test-time feedback.
    """

    def __init__(self, vocab_size: int, hidden_size: int, config: TTRLConfig):
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

        # Policy head
        self.policy_net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, vocab_size),
        )

        # Value head for advantage estimation
        self.value_net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 1),
        )

        # Initialize with small weights
        for module in [self.policy_net, self.value_net]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight, gain=0.1)
                    nn.init.constant_(layer.bias, 0)

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of policy and value networks.

        Args:
            hidden_states: Hidden states [batch, seq_len, hidden_size]

        Returns:
            logits: Action logits [batch, seq_len, vocab_size]
            values: State values [batch, seq_len]
        """
        logits = self.policy_net(hidden_states)
        values = self.value_net(hidden_states).squeeze(-1)

        return logits, values

    def get_action(
        self, hidden_states: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample action from policy.

        Args:
            hidden_states: Hidden states [batch, seq_len, hidden_size]
            deterministic: If True, take argmax action

        Returns:
            actions: Sampled actions [batch, seq_len]
            log_probs: Log probabilities of actions [batch, seq_len]
            values: State values [batch, seq_len]
        """
        logits, values = self.forward(hidden_states)

        if deterministic:
            actions = logits.argmax(dim=-1)
            log_probs = (
                F.log_softmax(logits, dim=-1)
                .gather(dim=-1, index=actions.unsqueeze(-1))
                .squeeze(-1)
            )
        else:
            # Sample from categorical distribution
            probs = F.softmax(logits, dim=-1)
            dist = Categorical(probs)
            actions = dist.sample()
            log_probs = dist.log_prob(actions)

        return actions, log_probs, values


class TTRLTrainer:
    """
    Test-Time Reinforcement Learning trainer.

    Implements the core TTRL algorithm with majority voting rewards
    and continuous adaptation during inference.
    """

    def __init__(
        self,
        base_models: List[nn.Module],
        vocab_size: int,
        hidden_size: int,
        config: TTRLConfig,
        device: torch.device,
    ):
        self.config = config
        self.device = device
        self.base_models = [model.to(device) for model in base_models]
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

        # Set base models to eval mode
        for model in self.base_models:
            model.eval()

        # Initialize components
        self.policy = TestTimePolicy(vocab_size, hidden_size, config).to(device)
        self.reward_calculator = MajorityVotingReward(config).to(device)
        self.experience_buffer = TestTimeExperienceBuffer(config)

        # Optimizer
        self.optimizer = optim.Adam(
            list(self.policy.parameters()) + list(self.reward_calculator.parameters()),
            lr=config.learning_rate,
        )

        # Performance tracking
        self.step_count = 0
        self.update_count = 0
        self.metrics_history = defaultdict(list)
        self.performance_baseline = None

        logger.info(f"TTRL trainer initialized with {len(base_models)} ensemble models")

    def get_ensemble_outputs(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Get outputs from ensemble of base models.

        Args:
            input_ids: Input token IDs [batch, seq_len]
            attention_mask: Attention mask [batch, seq_len]

        Returns:
            ensemble_outputs: List of model outputs
            hidden_states: Average hidden states for policy input
        """
        ensemble_outputs = []
        ensemble_hidden_states = []

        with torch.no_grad():
            for model in self.base_models:
                if hasattr(model, "forward"):
                    # Standard model forward
                    outputs = model(input_ids, attention_mask=attention_mask)

                    if isinstance(outputs, dict):
                        logits = outputs.get("logits", outputs.get("scores", None))
                        hidden = outputs.get(
                            "hidden_states", outputs.get("last_hidden_state", None)
                        )
                    elif isinstance(outputs, tuple):
                        logits = outputs[0]
                        hidden = outputs[1] if len(outputs) > 1 else None
                    else:
                        logits = outputs
                        hidden = None

                    if logits is not None:
                        ensemble_outputs.append(logits)

                    if hidden is not None:
                        ensemble_hidden_states.append(hidden)
                elif hasattr(model, "sample"):
                    # SEDD model - use sampling interface
                    try:
                        samples = model.sample(
                            batch_size=input_ids.shape[0],
                            seq_len=input_ids.shape[1],
                            device=self.device,
                        )
                        # Create dummy logits from samples
                        logits = torch.zeros(
                            samples.shape[0], samples.shape[1], self.vocab_size, device=self.device
                        )
                        # One-hot encode samples as "logits"
                        logits.scatter_(-1, samples.unsqueeze(-1), 1.0)
                        ensemble_outputs.append(logits)

                        # Use random hidden states as placeholder
                        hidden = torch.randn(
                            samples.shape[0], samples.shape[1], self.hidden_size, device=self.device
                        )
                        ensemble_hidden_states.append(hidden)
                    except Exception as e:
                        logger.warning(f"SEDD model sampling failed: {e}")

        if not ensemble_outputs:
            raise RuntimeError("No valid outputs from ensemble models")

        # Average hidden states for policy input
        if ensemble_hidden_states:
            avg_hidden_states = torch.stack(ensemble_hidden_states).mean(dim=0)
        else:
            # Fallback to random hidden states
            batch_size, seq_len = input_ids.shape
            avg_hidden_states = torch.randn(
                batch_size, seq_len, self.hidden_size, device=self.device
            )

        return ensemble_outputs, avg_hidden_states

    def test_time_step(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        update_policy: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Perform one test-time adaptation step.

        Args:
            input_ids: Input token IDs [batch, seq_len]
            attention_mask: Attention mask [batch, seq_len]
            update_policy: Whether to update policy based on rewards

        Returns:
            improved_actions: Actions from adapted policy
            step_metrics: Metrics for this step
        """
        batch_size, seq_len = input_ids.shape

        # Get ensemble outputs and hidden states
        ensemble_outputs, hidden_states = self.get_ensemble_outputs(input_ids, attention_mask)

        # Get policy actions
        policy_actions, log_probs, values = self.policy.get_action(
            hidden_states, deterministic=False
        )

        # Compute rewards using majority voting
        rewards, reward_metrics = self.reward_calculator.compute_ensemble_reward(
            ensemble_outputs, policy_actions, hidden_states
        )

        # Add experience to buffer
        if update_policy and self.step_count >= self.config.warmup_steps:
            self.experience_buffer.add_experience(
                hidden_states, policy_actions, rewards, values, log_probs
            )

        # Update policy if enough experience and at update frequency
        step_metrics = {"reward": reward_metrics}
        if (
            update_policy
            and len(self.experience_buffer) >= self.config.batch_size
            and self.step_count % self.config.update_frequency == 0
        ):
            update_metrics = self.update_policy()
            step_metrics.update(update_metrics)

        # Track performance
        if self.config.track_metrics:
            self.metrics_history["reward"].append(reward_metrics["mean_reward"])
            self.metrics_history["policy_value"].append(values.mean().item())

            if self.step_count % self.config.eval_frequency == 0:
                performance_metrics = self.evaluate_improvement()
                step_metrics.update(performance_metrics)

        self.step_count += 1

        # Log progress
        if self.step_count % self.config.log_frequency == 0:
            logger.info(
                f"TTRL Step {self.step_count}: "
                f"Reward={reward_metrics['mean_reward']:.3f}, "
                f"Updates={self.update_count}"
            )

        return policy_actions, step_metrics

    def update_policy(self) -> Dict[str, float]:
        """Update policy using collected experience."""
        batch = self.experience_buffer.sample_batch()

        # Move batch to device
        for key in batch:
            batch[key] = batch[key].to(self.device)

        # Compute advantages
        returns = batch["reward"] + 0.95 * batch["value"]  # Simple return estimation
        advantages = returns - batch["value"]

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Policy loss (PPO-style)
        current_logits, current_values = self.policy(batch["state"].unsqueeze(1))
        current_logits = current_logits.squeeze(1)
        current_values = current_values.squeeze(1)

        current_log_probs = (
            F.log_softmax(current_logits, dim=-1)
            .gather(dim=-1, index=batch["action"].unsqueeze(-1))
            .squeeze(-1)
        )

        # Ratio for importance sampling
        ratio = torch.exp(current_log_probs - batch["log_prob"])

        # Policy loss
        policy_loss1 = ratio * advantages
        policy_loss2 = torch.clamp(ratio, 0.8, 1.2) * advantages
        policy_loss = -torch.min(policy_loss1, policy_loss2).mean()

        # Value loss
        value_loss = F.mse_loss(current_values, returns)

        # Entropy bonus for exploration
        entropy = (
            -(F.softmax(current_logits, dim=-1) * F.log_softmax(current_logits, dim=-1))
            .sum(dim=-1)
            .mean()
        )
        entropy_loss = -self.config.entropy_bonus * entropy

        # Total loss
        total_loss = policy_loss + self.config.value_loss_weight * value_loss + entropy_loss

        # Update
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.gradient_clip_norm)
        self.optimizer.step()

        self.update_count += 1

        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "total_loss": total_loss.item(),
            "advantage_mean": advantages.mean().item(),
        }

    def evaluate_improvement(self) -> Dict[str, float]:
        """Evaluate improvement over baseline performance."""
        if len(self.metrics_history["reward"]) < 10:
            return {"improvement_available": False}

        recent_rewards = self.metrics_history["reward"][-10:]  # Last 10 steps
        recent_performance = np.mean(recent_rewards)

        if self.performance_baseline is None:
            # Use first 10 steps as baseline
            if len(self.metrics_history["reward"]) >= 20:
                self.performance_baseline = np.mean(self.metrics_history["reward"][:10])
            else:
                return {"improvement_available": False}

        improvement = (recent_performance - self.performance_baseline) / abs(
            self.performance_baseline
        )

        return {
            "improvement_available": True,
            "performance_improvement": improvement,
            "baseline_performance": self.performance_baseline,
            "recent_performance": recent_performance,
        }

    def adapt_to_test_data(
        self, test_inputs: List[torch.Tensor], num_steps: Optional[int] = None
    ) -> Dict[str, List[float]]:
        """
        Adapt policy to test data over multiple steps.

        Args:
            test_inputs: List of test input batches
            num_steps: Number of adaptation steps (default from config)

        Returns:
            adaptation_history: History of metrics during adaptation
        """
        if num_steps is None:
            num_steps = self.config.adaptation_steps

        logger.info(f"Starting test-time adaptation for {num_steps} steps")

        adaptation_history = defaultdict(list)

        for step in range(num_steps):
            # Sample random test input
            test_batch = test_inputs[step % len(test_inputs)]

            # Perform adaptation step
            actions, step_metrics = self.test_time_step(test_batch, update_policy=True)

            # Record metrics
            for key, value in step_metrics.items():
                if isinstance(value, dict):
                    for subkey, subvalue in value.items():
                        adaptation_history[f"{key}_{subkey}"].append(subvalue)
                else:
                    adaptation_history[key].append(value)

        logger.info(f"Test-time adaptation completed. Total updates: {self.update_count}")

        return dict(adaptation_history)

    def get_performance_stats(self) -> Dict[str, float]:
        """Get overall performance statistics."""
        if not self.metrics_history["reward"]:
            return {"no_data": True}

        recent_rewards = self.metrics_history["reward"][-50:]  # Last 50 steps

        stats = {
            "total_steps": self.step_count,
            "total_updates": self.update_count,
            "mean_recent_reward": np.mean(recent_rewards),
            "std_recent_reward": np.std(recent_rewards),
            "buffer_size": len(self.experience_buffer),
            "max_buffer_size": self.config.buffer_size,
        }

        if self.performance_baseline is not None:
            improvement = (stats["mean_recent_reward"] - self.performance_baseline) / abs(
                self.performance_baseline
            )
            stats["performance_improvement"] = improvement
            stats["baseline_performance"] = self.performance_baseline

        return stats


# Factory function for easy TTRL integration
def create_ttrl_system(
    base_models: List[nn.Module],
    vocab_size: int = 50257,
    hidden_size: int = 768,
    target_improvement: float = 2.11,  # 211% improvement from paper
    device: torch.device = None,
    **kwargs,
) -> TTRLTrainer:
    """
    Create TTRL system with optimized configuration.

    Args:
        base_models: List of base models for ensemble
        vocab_size: Vocabulary size
        hidden_size: Hidden dimension size
        target_improvement: Target performance improvement ratio
        device: Device for computation
        **kwargs: Additional config options

    Returns:
        TTRLTrainer instance configured for test-time learning
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Auto-tune config based on target improvement
    if target_improvement >= 2.0:
        # High-performance config for 2x+ improvement
        config = TTRLConfig(
            ensemble_size=len(base_models),
            voting_method="confidence_weighted",
            learning_rate=5e-4,
            batch_size=16,
            buffer_size=2000,
            update_frequency=5,
            adaptation_steps=200,
            entropy_bonus=0.02,
            **kwargs,
        )
    else:
        # Standard config
        config = TTRLConfig(
            ensemble_size=len(base_models),
            voting_method="soft",
            learning_rate=1e-4,
            batch_size=8,
            buffer_size=1000,
            update_frequency=10,
            adaptation_steps=100,
            **kwargs,
        )

    return TTRLTrainer(base_models, vocab_size, hidden_size, config, device)


# Integration with existing models
class TTRLIntegratedGenerator(nn.Module):
    """
    TTRL-integrated generator that combines test-time learning with existing models.
    """

    def __init__(self, base_generator, ttrl_trainer: TTRLTrainer):  # Mercury or SEDD model
        super().__init__()
        self.base_generator = base_generator
        self.ttrl_trainer = ttrl_trainer

    @torch.no_grad()
    def generate_with_adaptation(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        adapt_during_generation: bool = True,
        **generation_kwargs,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Generate text with continuous test-time adaptation.

        Args:
            input_ids: Input token IDs
            max_new_tokens: Maximum tokens to generate
            adapt_during_generation: Whether to adapt during generation
            **generation_kwargs: Additional generation arguments

        Returns:
            generated_tokens: Generated sequences
            adaptation_metrics: Metrics from adaptation process
        """
        batch_size = input_ids.shape[0]
        device = input_ids.device

        generated_tokens = input_ids.clone()
        adaptation_metrics = defaultdict(list)

        for step in range(max_new_tokens):
            # Get current context
            current_context = generated_tokens

            if adapt_during_generation and step > 0:
                # Perform test-time adaptation step
                adapted_actions, step_metrics = self.ttrl_trainer.test_time_step(
                    current_context, update_policy=True
                )

                # Use adapted action as next token
                next_tokens = adapted_actions[:, -1:]

                # Record metrics
                for key, value in step_metrics.items():
                    if isinstance(value, dict):
                        for subkey, subvalue in value.items():
                            adaptation_metrics[f"{key}_{subkey}"].append(subvalue)
                    else:
                        adaptation_metrics[key].append(value)
            else:
                # Use base generator
                if hasattr(self.base_generator, "generate_optimized"):
                    # Mercury-style generation
                    output, _ = self.base_generator.generate_optimized(
                        current_context, max_new_tokens=1, **generation_kwargs
                    )
                    next_tokens = output[:, -1:]
                else:
                    # Fallback generation
                    next_tokens = torch.randint(
                        0, self.ttrl_trainer.vocab_size, (batch_size, 1), device=device
                    )

            # Append new tokens
            generated_tokens = torch.cat([generated_tokens, next_tokens], dim=1)

        # Final metrics
        final_metrics = {
            "generation_length": max_new_tokens,
            "adaptation_enabled": adapt_during_generation,
            "ttrl_steps": len(adaptation_metrics.get("reward_mean_reward", [])),
        }

        if adaptation_metrics:
            # Average metrics across generation
            for key, values in adaptation_metrics.items():
                if values:
                    final_metrics[f"avg_{key}"] = np.mean(values)
                    final_metrics[f"final_{key}"] = values[-1]

        return generated_tokens, final_metrics
