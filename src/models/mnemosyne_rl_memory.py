"""
RL-Enhanced Memory Controller for Titans

Implements reinforcement learning to intelligently decide what to remember.
This module can be enabled/disabled via hyperparameters.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RLMemoryConfig:
    """Configuration for RL-based memory management."""

    # Enable/disable RL memory controller
    use_rl_memory_controller: bool = False

    # RL algorithm
    rl_algorithm: str = "ppo"  # ppo, a2c, dqn

    # Action space
    memory_actions: List[str] = field(
        default_factory=lambda: [
            "store_high_priority",
            "store_normal",
            "store_compressed",
            "skip",
            "consolidate_similar",
        ]
    )

    # State features
    state_features: List[str] = field(
        default_factory=lambda: [
            "surprise_score",
            "memory_usage_ratio",
            "recent_recall_rate",
            "semantic_similarity_to_memory",
            "time_since_last_store",
            "current_loss",
        ]
    )

    # Reward design
    storage_cost: float = -0.01  # Penalty for storing
    recall_reward: float = 1.0  # Reward when memory is useful
    redundancy_penalty: float = -0.5  # Penalty for duplicate memories
    consolidation_bonus: float = 0.3  # Reward for successful consolidation

    # Training parameters
    learning_rate: float = 3e-4
    discount_factor: float = 0.95
    ppo_clip_ratio: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01

    # Memory for training
    replay_buffer_size: int = 10000
    batch_size: int = 64
    update_frequency: int = 100  # Update policy every N decisions

    # Exploration
    initial_epsilon: float = 1.0
    final_epsilon: float = 0.1
    epsilon_decay_steps: int = 10000


class MemoryStateEncoder(nn.Module):
    """Encodes the current state for RL decision making."""

    def __init__(self, config: RLMemoryConfig, hidden_dim: int):
        super().__init__()
        self.config = config

        # Feature extractors
        self.surprise_encoder = nn.Linear(1, 64)
        self.memory_stats_encoder = nn.Linear(5, 64)  # usage, recalls, etc.
        self.semantic_encoder = nn.Linear(hidden_dim, 128)

        # Combine all features
        feature_dim = 64 + 64 + 128
        self.state_projector = nn.Sequential(
            nn.Linear(feature_dim, 256), nn.ReLU(), nn.LayerNorm(256), nn.Linear(256, 256)
        )

    def forward(
        self,
        hidden_state: torch.Tensor,
        surprise_score: torch.Tensor,
        memory_stats: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Encode current state for RL decision."""
        # Encode different aspects
        surprise_feat = self.surprise_encoder(surprise_score.unsqueeze(-1))

        memory_feat = self.memory_stats_encoder(
            torch.stack(
                [
                    memory_stats["usage_ratio"],
                    memory_stats["recent_recall_rate"],
                    memory_stats["avg_memory_age"],
                    memory_stats["semantic_diversity"],
                    memory_stats["time_since_last_store"],
                ],
                dim=-1,
            )
        )

        semantic_feat = self.semantic_encoder(hidden_state.mean(dim=1))  # Pool sequence

        # Combine features
        combined = torch.cat([surprise_feat, memory_feat, semantic_feat], dim=-1)
        state = self.state_projector(combined)

        return state


class MemoryPolicyNetwork(nn.Module):
    """Policy network for memory decisions."""

    def __init__(self, config: RLMemoryConfig, state_dim: int = 256):
        super().__init__()
        self.config = config
        self.num_actions = len(config.memory_actions)

        # Actor network (policy)
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, self.num_actions),
        )

        # Critic network (value function)
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

        # Importance estimator (for priority storage)
        self.importance_head = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(), nn.Linear(128, 1), nn.Sigmoid()
        )

    def forward(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass returning policy, value, and importance."""
        action_logits = self.actor(state)
        value = self.critic(state)
        importance = self.importance_head(state)

        return {"action_logits": action_logits, "value": value, "importance": importance}


class ReplayBuffer:
    """Experience replay for off-policy RL training."""

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, experience: Dict[str, Any]):
        """Add experience to buffer."""
        self.buffer.append(experience)

    def sample(self, batch_size: int) -> List[Dict[str, Any]]:
        """Sample batch of experiences."""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        return [self.buffer[i] for i in indices]

    def __len__(self):
        return len(self.buffer)


class RLMemoryController(nn.Module):
    """Main RL controller for intelligent memory management."""

    def __init__(self, config: RLMemoryConfig, hidden_dim: int, device: torch.device):
        super().__init__()
        self.config = config
        self.device = device

        # Only initialize if RL is enabled
        if not config.use_rl_memory_controller:
            return

        # Core components
        self.state_encoder = MemoryStateEncoder(config, hidden_dim)
        self.policy_network = MemoryPolicyNetwork(config)

        # Training components
        self.optimizer = torch.optim.Adam(
            list(self.state_encoder.parameters()) + list(self.policy_network.parameters()),
            lr=config.learning_rate,
        )

        self.replay_buffer = ReplayBuffer(config.replay_buffer_size)

        # Tracking
        self.steps = 0
        self.episode_rewards = []
        self.pending_experiences = {}  # Track decisions for delayed rewards

        # Move to device
        self.to(device)

    def decide(
        self,
        hidden_state: torch.Tensor,
        surprise_score: torch.Tensor,
        memory_stats: Dict[str, torch.Tensor],
        training: bool = True,
    ) -> Tuple[str, float, Dict[str, Any]]:
        """
        Decide what to do with current input.

        Returns:
            action: The chosen memory action
            importance: Estimated importance (0-1)
            info: Additional information for logging
        """
        if not self.config.use_rl_memory_controller:
            # Fallback to simple surprise-based decision
            if surprise_score > 0.5:
                return "store_normal", surprise_score.item(), {}
            else:
                return "skip", 0.0, {}

        # Encode state
        state = self.state_encoder(hidden_state, surprise_score, memory_stats)

        # Get policy outputs
        outputs = self.policy_network(state)
        action_logits = outputs["action_logits"]
        value = outputs["value"]
        importance = outputs["importance"]

        # Sample action
        if training:
            # Epsilon-greedy exploration
            epsilon = self._get_epsilon()
            if torch.rand(1).item() < epsilon:
                action_idx = torch.randint(0, self.num_actions, (1,)).item()
            else:
                action_probs = F.softmax(action_logits, dim=-1)
                action_idx = torch.multinomial(action_probs, 1).item()
        else:
            # Greedy action during inference
            action_idx = torch.argmax(action_logits, dim=-1).item()

        action = self.config.memory_actions[action_idx]

        # Store experience for training
        if training:
            experience = {
                "state": state.detach(),
                "action": action_idx,
                "action_logits": action_logits.detach(),
                "value": value.detach(),
                "surprise_score": surprise_score.item(),
                "timestamp": self.steps,
            }
            self.pending_experiences[self.steps] = experience

        self.steps += 1

        # Update policy periodically
        if training and self.steps % self.config.update_frequency == 0:
            self._update_policy()

        info = {
            "action_probs": F.softmax(action_logits, dim=-1).detach().cpu().numpy(),
            "value_estimate": value.item(),
            "epsilon": self._get_epsilon() if training else 0.0,
        }

        return action, importance.item(), info

    def register_outcome(self, decision_timestamp: int, outcome: Dict[str, Any]):
        """
        Register the outcome of a memory decision for computing rewards.

        Args:
            decision_timestamp: When the decision was made
            outcome: What happened (was memory recalled? was it useful?)
        """
        if decision_timestamp not in self.pending_experiences:
            return

        experience = self.pending_experiences.pop(decision_timestamp)

        # Compute reward based on outcome
        reward = self._compute_reward(
            action=self.config.memory_actions[experience["action"]], outcome=outcome
        )

        experience["reward"] = reward
        experience["outcome"] = outcome

        # Add to replay buffer
        self.replay_buffer.push(experience)

    def _compute_reward(self, action: str, outcome: Dict[str, Any]) -> float:
        """Compute reward for a memory decision."""
        reward = 0.0

        # Base action costs/rewards
        if action.startswith("store"):
            reward += self.config.storage_cost
        elif action == "consolidate_similar":
            if outcome.get("consolidation_successful", False):
                reward += self.config.consolidation_bonus

        # Outcome-based rewards
        if outcome.get("memory_recalled", False):
            recall_utility = outcome.get("recall_utility", 0.0)
            reward += self.config.recall_reward * recall_utility

        if outcome.get("redundant_memory", False):
            reward += self.config.redundancy_penalty

        return reward

    def _update_policy(self):
        """Update policy using PPO."""
        if len(self.replay_buffer) < self.config.batch_size:
            return

        # Sample batch
        batch = self.replay_buffer.sample(self.config.batch_size)

        # Prepare batch tensors
        states = torch.stack([exp["state"] for exp in batch])
        actions = torch.tensor([exp["action"] for exp in batch], device=self.device)
        old_log_probs = torch.stack(
            [F.log_softmax(exp["action_logits"], dim=-1)[exp["action"]] for exp in batch]
        )
        rewards = torch.tensor([exp.get("reward", 0.0) for exp in batch], device=self.device)

        # Forward pass
        outputs = self.policy_network(states)
        action_logits = outputs["action_logits"]
        values = outputs["value"].squeeze()

        # Compute advantages
        advantages = rewards - values.detach()

        # PPO loss
        log_probs = F.log_softmax(action_logits, dim=-1)
        selected_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze()

        ratio = torch.exp(selected_log_probs - old_log_probs)
        clipped_ratio = torch.clamp(
            ratio, 1 - self.config.ppo_clip_ratio, 1 + self.config.ppo_clip_ratio
        )

        policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()

        # Value loss
        value_loss = F.mse_loss(values, rewards)

        # Entropy bonus
        entropy = -(log_probs * torch.exp(log_probs)).sum(dim=-1).mean()

        # Combined loss
        loss = (
            policy_loss
            + self.config.value_loss_coef * value_loss
            - self.config.entropy_coef * entropy
        )

        # Update
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 0.5)
        self.optimizer.step()

    def _get_epsilon(self) -> float:
        """Get current exploration rate."""
        decay_progress = min(self.steps / self.config.epsilon_decay_steps, 1.0)
        epsilon = (self.config.initial_epsilon - self.config.final_epsilon) * (
            1 - decay_progress
        ) + self.config.final_epsilon
        return epsilon

    @property
    def num_actions(self) -> int:
        return len(self.config.memory_actions)


# Integration with Titans Memory System
class MnemosyneMemoryWithRL(nn.Module):
    """Mnemosyne memory system with optional RL controller."""

    def __init__(
        self, memory_config, rl_config: RLMemoryConfig, hidden_dim: int, device: torch.device
    ):
        super().__init__()
        self.memory_config = memory_config
        self.rl_config = rl_config

        # Standard Mnemosyne memory components
        self.memory_bank = []  # Simplified for example
        self.memory_network = nn.Linear(hidden_dim, hidden_dim)

        # RL controller (only if enabled)
        self.rl_controller = RLMemoryController(rl_config, hidden_dim, device)

        # Memory statistics tracking
        self.memory_stats = {
            "total_stores": 0,
            "total_recalls": 0,
            "successful_recalls": 0,
            "last_store_time": 0,
        }

    def process_input(
        self, hidden_state: torch.Tensor, surprise_score: torch.Tensor, training: bool = True
    ) -> Dict[str, Any]:
        """Process input and decide whether to store in memory."""
        # Compute memory statistics
        memory_stats_tensor = self._compute_memory_stats()

        # Get RL decision
        action, importance, info = self.rl_controller.decide(
            hidden_state=hidden_state,
            surprise_score=surprise_score,
            memory_stats=memory_stats_tensor,
            training=training,
        )

        # Execute action
        stored = False
        if action.startswith("store"):
            self._store_memory(hidden_state, importance, compress=(action == "store_compressed"))
            stored = True
            self.memory_stats["total_stores"] += 1
            self.memory_stats["last_store_time"] = self.rl_controller.steps

        elif action == "consolidate_similar":
            success = self._consolidate_memories()
            # Register outcome immediately for consolidation
            self.rl_controller.register_outcome(
                self.rl_controller.steps - 1, {"consolidation_successful": success}
            )

        return {"action": action, "importance": importance, "stored": stored, "rl_info": info}

    def recall(self, query: torch.Tensor, k: int = 5) -> Tuple[List[torch.Tensor], Dict]:
        """Recall memories with tracking for RL rewards."""
        if not self.memory_bank:
            return [], {"memory_recalled": False}

        # Simple recall (would be more sophisticated in practice)
        recalled_memories = (
            self.memory_bank[-k:] if len(self.memory_bank) >= k else self.memory_bank
        )

        self.memory_stats["total_recalls"] += 1

        # Compute recall utility (would be based on actual usefulness)
        utility = torch.rand(1).item()  # Placeholder

        if recalled_memories:
            self.memory_stats["successful_recalls"] += 1
            outcome = {
                "memory_recalled": True,
                "recall_utility": utility,
                "num_memories_used": len(recalled_memories),
            }
        else:
            outcome = {"memory_recalled": False}

        return recalled_memories, outcome

    def _compute_memory_stats(self) -> Dict[str, torch.Tensor]:
        """Compute current memory statistics for RL state."""
        usage_ratio = len(self.memory_bank) / max(self.memory_config.capacity, 1)
        recall_rate = self.memory_stats["successful_recalls"] / max(
            self.memory_stats["total_recalls"], 1
        )

        # Time-based features
        time_since_store = self.rl_controller.steps - self.memory_stats["last_store_time"]

        return {
            "usage_ratio": torch.tensor(usage_ratio),
            "recent_recall_rate": torch.tensor(recall_rate),
            "avg_memory_age": torch.tensor(100.0),  # Placeholder
            "semantic_diversity": torch.tensor(0.5),  # Placeholder
            "time_since_last_store": torch.tensor(time_since_store / 100.0),
        }

    def _store_memory(self, memory: torch.Tensor, importance: float, compress: bool = False):
        """Store memory with optional compression."""
        if compress:
            # Simple compression (would be more sophisticated)
            memory = memory.mean(dim=1, keepdim=True)

        self.memory_bank.append(
            {
                "content": memory,
                "importance": importance,
                "timestamp": self.rl_controller.steps,
                "compressed": compress,
            }
        )

    def _consolidate_memories(self) -> bool:
        """Consolidate similar memories."""
        if len(self.memory_bank) < 2:
            return False

        # Placeholder consolidation logic
        # Would actually merge similar memories
        if len(self.memory_bank) > self.memory_config.capacity * 0.9:
            # Remove oldest low-importance memories
            self.memory_bank = sorted(
                self.memory_bank, key=lambda x: x["importance"], reverse=True
            )[: int(self.memory_config.capacity * 0.8)]
            return True

        return False


# Example usage
if __name__ == "__main__":
    # Configuration
    rl_config = RLMemoryConfig(
        use_rl_memory_controller=True, rl_algorithm="ppo", storage_cost=-0.01, recall_reward=1.0
    )

    # Create memory system
    memory_config = type("MemConfig", (), {"capacity": 1000})()
    memory_system = MnemosyneMemoryWithRL(
        memory_config=memory_config, rl_config=rl_config, hidden_dim=768, device=torch.device("cpu")
    )

    # Test decision making
    hidden = torch.randn(1, 10, 768)
    surprise = torch.tensor(0.7)

    result = memory_system.process_input(hidden, surprise, training=True)
    print(f"RL Decision: {result['action']}")
    print(f"Importance: {result['importance']:.3f}")
    print(f"Action probabilities: {result['rl_info']['action_probs']}")
