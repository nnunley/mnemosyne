"""
Mnemosyne Training Schedule

Implements a multi-phase training schedule inspired by SmolLM's approach,
with specific phases for memory preconditioning and progressive capability building.
"""

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class TrainingPhase(Enum):
    """Training phases for Mnemosyne."""

    # Phase 1: Foundation
    LANGUAGE_MODELING = "language_modeling"
    DIFFUSION_BASICS = "diffusion_basics"

    # Phase 2: Memory Preconditioning
    MEMORY_PRETRAINING = "memory_pretraining"
    MEMORY_CURRICULUM = "memory_curriculum"

    # Phase 3: Integration
    MEMORY_INTEGRATION = "memory_integration"
    PARALLEL_GENERATION = "parallel_generation"

    # Phase 4: Advanced
    REASONING_ENHANCEMENT = "reasoning_enhancement"
    LONG_CONTEXT = "long_context"

    # Phase 5: Fine-tuning
    INSTRUCTION_TUNING = "instruction_tuning"
    REINFORCEMENT_LEARNING = "reinforcement_learning"


@dataclass
class PhaseConfig:
    """Configuration for each training phase."""

    name: TrainingPhase
    duration_steps: int
    learning_rate: float
    batch_size: int

    # Data mixture
    data_sources: Dict[str, float] = field(default_factory=dict)

    # Special configurations
    special_config: Dict[str, Any] = field(default_factory=dict)

    # Evaluation metrics
    eval_metrics: List[str] = field(default_factory=list)

    # Transition criteria
    transition_metric: str = "loss"
    transition_threshold: float = 0.0


@dataclass
class MnemosyneTrainingSchedule:
    """Complete training schedule for Mnemosyne."""

    # Total training budget
    total_steps: int = 1_000_000
    base_learning_rate: float = 3e-4
    base_batch_size: int = 32

    # Memory-specific settings
    memory_warmup_steps: int = 50_000
    memory_pretrain_ratio: float = 0.1  # 10% of training for memory conditioning

    # Schedule type
    schedule_type: str = "staged"  # staged, continuous, or adaptive

    # Checkpointing
    checkpoint_frequency: int = 10_000
    keep_n_checkpoints: int = 5


class SmolLMInspiredScheduler:
    """
    Training scheduler inspired by SmolLM's approach:
    1. Start with simple tasks
    2. Gradually increase complexity
    3. Add capabilities in stages
    4. Fine-tune on specific tasks
    """

    def __init__(self, config: MnemosyneTrainingSchedule):
        self.config = config
        self.current_step = 0
        self.current_phase_idx = 0
        self.phase_start_step = 0

        # Define training phases
        self.phases = self._create_training_phases()

        # Learning rate scheduler
        self.lr_scheduler_type = "cosine_with_warmup"

        # Data mixture controller
        self.data_mixer = DataMixtureController()

    def _create_training_phases(self) -> List[PhaseConfig]:
        """Create the full training schedule."""
        total_steps = self.config.total_steps

        phases = [
            # Phase 1: Foundation (20% of training)
            PhaseConfig(
                name=TrainingPhase.LANGUAGE_MODELING,
                duration_steps=int(0.1 * total_steps),
                learning_rate=self.config.base_learning_rate,
                batch_size=self.config.base_batch_size,
                data_sources={"web_text": 0.5, "wikipedia": 0.3, "books": 0.2},
                special_config={
                    "use_memory": False,  # No memory yet
                    "diffusion_steps": 100,  # Simple diffusion
                    "loss_type": "elbo",  # Start with standard loss
                },
                eval_metrics=["perplexity", "loss"],
                transition_threshold=2.5,  # Move on when perplexity < 2.5
            ),
            PhaseConfig(
                name=TrainingPhase.DIFFUSION_BASICS,
                duration_steps=int(0.1 * total_steps),
                learning_rate=self.config.base_learning_rate * 0.8,
                batch_size=self.config.base_batch_size,
                data_sources={"web_text": 0.6, "code": 0.2, "wikipedia": 0.2},
                special_config={
                    "use_memory": False,
                    "diffusion_steps": 500,
                    "loss_type": "score_entropy",  # Switch to SEDD loss
                    "schedule_type": "cosine",
                },
                eval_metrics=["perplexity", "generation_quality"],
                transition_threshold=2.0,
            ),
            # Phase 2: Memory Preconditioning (15% of training)
            PhaseConfig(
                name=TrainingPhase.MEMORY_PRETRAINING,
                duration_steps=int(0.05 * total_steps),
                learning_rate=self.config.base_learning_rate * 0.5,
                batch_size=self.config.base_batch_size // 2,  # Smaller batches for memory tasks
                data_sources={
                    "synthetic_memory_tasks": 0.7,  # Copy, recall, etc.
                    "web_text": 0.3,  # Keep some language modeling
                },
                special_config={
                    "use_memory": True,
                    "memory_only_training": True,  # Focus on memory
                    "memory_tasks": ["copy", "associative_recall", "selective_memory"],
                    "meta_learning": True,
                    "memory_dropout": 0.2,
                },
                eval_metrics=["memory_recall_accuracy", "memory_efficiency"],
                transition_threshold=0.85,  # 85% accuracy on memory tasks
            ),
            PhaseConfig(
                name=TrainingPhase.MEMORY_CURRICULUM,
                duration_steps=int(0.1 * total_steps),
                learning_rate=self.config.base_learning_rate * 0.7,
                batch_size=self.config.base_batch_size,
                data_sources={"long_documents": 0.4, "dialogue": 0.3, "structured_data": 0.3},
                special_config={
                    "use_memory": True,
                    "curriculum_stages": [
                        {"context_length": 1024, "memory_capacity": 1000},
                        {"context_length": 4096, "memory_capacity": 5000},
                        {"context_length": 16384, "memory_capacity": 20000},
                        {"context_length": 65536, "memory_capacity": 100000},
                    ],
                    "memory_rl_training": True,  # Train RL controller
                },
                eval_metrics=["long_context_perplexity", "memory_usage_efficiency"],
                transition_threshold=1.8,
            ),
            # Phase 3: Integration (25% of training)
            PhaseConfig(
                name=TrainingPhase.MEMORY_INTEGRATION,
                duration_steps=int(0.15 * total_steps),
                learning_rate=self.config.base_learning_rate,
                batch_size=self.config.base_batch_size,
                data_sources={"all_data": 1.0},  # Full data mixture
                special_config={
                    "use_memory": True,
                    "memory_integration_mode": "full",
                    "test_time_adaptation": True,
                    "parallel_generation": False,  # Not yet
                },
                eval_metrics=["perplexity", "memory_recall", "generation_quality"],
                transition_threshold=1.5,
            ),
            PhaseConfig(
                name=TrainingPhase.PARALLEL_GENERATION,
                duration_steps=int(0.1 * total_steps),
                learning_rate=self.config.base_learning_rate * 0.8,
                batch_size=self.config.base_batch_size * 2,  # Larger batches for parallel
                data_sources={"all_data": 1.0},
                special_config={
                    "use_memory": True,
                    "parallel_generation": True,
                    "mercury_coarse_to_fine": True,
                    "speculative_decoding": True,
                },
                eval_metrics=["generation_speed", "quality_vs_speed"],
                transition_threshold=100,  # 100+ tokens/sec
            ),
            # Phase 4: Advanced (20% of training)
            PhaseConfig(
                name=TrainingPhase.REASONING_ENHANCEMENT,
                duration_steps=int(0.1 * total_steps),
                learning_rate=self.config.base_learning_rate * 0.5,
                batch_size=self.config.base_batch_size,
                data_sources={"reasoning_tasks": 0.5, "code": 0.3, "math": 0.2},
                special_config={
                    "use_memory": True,
                    "neurosymbolic_integration": True,
                    "latent_reasoning_depth": 5,
                    "reasoning_curriculum": True,
                },
                eval_metrics=["reasoning_accuracy", "logical_consistency"],
                transition_threshold=0.7,  # 70% on reasoning benchmarks
            ),
            PhaseConfig(
                name=TrainingPhase.LONG_CONTEXT,
                duration_steps=int(0.1 * total_steps),
                learning_rate=self.config.base_learning_rate * 0.3,
                batch_size=max(1, self.config.base_batch_size // 8),  # Very long sequences
                data_sources={"books": 0.5, "long_documents": 0.5},
                special_config={
                    "use_memory": True,
                    "max_context_length": 2_000_000,  # 2M tokens!
                    "memory_compression": True,
                    "hierarchical_memory": True,
                },
                eval_metrics=["long_range_coherence", "memory_efficiency"],
                transition_threshold=1.3,
            ),
            # Phase 5: Fine-tuning (10% of training)
            PhaseConfig(
                name=TrainingPhase.INSTRUCTION_TUNING,
                duration_steps=int(0.05 * total_steps),
                learning_rate=self.config.base_learning_rate * 0.1,
                batch_size=self.config.base_batch_size,
                data_sources={"instruction_data": 0.8, "dialogue": 0.2},
                special_config={
                    "use_memory": True,
                    "instruction_following": True,
                    "memory_for_context": True,
                },
                eval_metrics=["instruction_following", "helpfulness"],
                transition_threshold=0.8,
            ),
            PhaseConfig(
                name=TrainingPhase.REINFORCEMENT_LEARNING,
                duration_steps=int(0.05 * total_steps),
                learning_rate=self.config.base_learning_rate * 0.05,
                batch_size=self.config.base_batch_size // 2,
                data_sources={"rl_prompts": 1.0},
                special_config={
                    "use_memory": True,
                    "rl_algorithm": "ppo",
                    "reward_model": "constitutional_ai",
                    "memory_rl_joint_training": True,
                },
                eval_metrics=["reward_score", "safety_score"],
                transition_threshold=0.9,
            ),
        ]

        return phases

    def get_current_phase(self) -> PhaseConfig:
        """Get the current training phase."""
        return self.phases[self.current_phase_idx]

    def step(self) -> Dict[str, Any]:
        """Take one training step and return current configuration."""
        self.current_step += 1
        current_phase = self.get_current_phase()

        # Check if we should transition to next phase
        if self._should_transition():
            self._transition_to_next_phase()
            current_phase = self.get_current_phase()

        # Get learning rate for this step
        lr = self._get_learning_rate()

        # Get data mixture for this step
        data_mixture = self.data_mixer.get_mixture(current_phase.data_sources, self.current_step)

        return {
            "phase": current_phase.name.value,
            "step": self.current_step,
            "phase_progress": self._get_phase_progress(),
            "learning_rate": lr,
            "batch_size": current_phase.batch_size,
            "data_mixture": data_mixture,
            "special_config": current_phase.special_config,
            "eval_metrics": current_phase.eval_metrics,
        }

    def _should_transition(self) -> bool:
        """Check if we should move to the next phase."""
        current_phase = self.get_current_phase()
        phase_steps = self.current_step - self.phase_start_step

        # Time-based transition
        if phase_steps >= current_phase.duration_steps:
            return True

        # Metric-based transition (would need actual metrics)
        # if self.get_metric(current_phase.transition_metric) < current_phase.transition_threshold:
        #     return True

        return False

    def _transition_to_next_phase(self):
        """Move to the next training phase."""
        if self.current_phase_idx < len(self.phases) - 1:
            self.current_phase_idx += 1
            self.phase_start_step = self.current_step

            print(f"\n🎯 Transitioning to phase: {self.get_current_phase().name.value}")
            print(f"   Step: {self.current_step}/{self.config.total_steps}")

    def _get_phase_progress(self) -> float:
        """Get progress within current phase (0-1)."""
        current_phase = self.get_current_phase()
        phase_steps = self.current_step - self.phase_start_step
        return min(1.0, phase_steps / current_phase.duration_steps)

    def _get_learning_rate(self) -> float:
        """Calculate learning rate with warmup and decay."""
        current_phase = self.get_current_phase()
        base_lr = current_phase.learning_rate

        # Warmup within each phase
        phase_warmup_steps = min(5000, current_phase.duration_steps // 10)
        phase_steps = self.current_step - self.phase_start_step

        if phase_steps < phase_warmup_steps:
            # Linear warmup
            warmup_factor = phase_steps / phase_warmup_steps
            return base_lr * warmup_factor

        # Cosine decay within phase
        if self.lr_scheduler_type == "cosine_with_warmup":
            progress = (phase_steps - phase_warmup_steps) / (
                current_phase.duration_steps - phase_warmup_steps
            )
            cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))
            return base_lr * cosine_factor

        return base_lr


class DataMixtureController:
    """Controls data mixture with smooth transitions."""

    def __init__(self, transition_steps: int = 1000):
        self.transition_steps = transition_steps
        self.previous_mixture = None
        self.target_mixture = None
        self.transition_start = None

    def get_mixture(self, target: Dict[str, float], current_step: int) -> Dict[str, float]:
        """Get data mixture with smooth transitions between phases."""
        if self.target_mixture != target:
            # New target, start transition
            self.previous_mixture = self.target_mixture or target
            self.target_mixture = target
            self.transition_start = current_step

        if self.transition_start is None:
            return target

        # Calculate transition progress
        transition_progress = min(
            1.0, (current_step - self.transition_start) / self.transition_steps
        )

        # Smooth interpolation
        mixture = {}
        all_keys = set(self.previous_mixture.keys()) | set(self.target_mixture.keys())

        for key in all_keys:
            prev_weight = self.previous_mixture.get(key, 0.0)
            target_weight = self.target_mixture.get(key, 0.0)

            # Smooth transition
            weight = prev_weight + (target_weight - prev_weight) * transition_progress
            if weight > 0:
                mixture[key] = weight

        # Normalize
        total = sum(mixture.values())
        return {k: v / total for k, v in mixture.items()}


class MemoryWarmupScheduler:
    """Special scheduler for memory warmup during training."""

    def __init__(self, warmup_steps: int):
        self.warmup_steps = warmup_steps

    def get_memory_config(self, step: int) -> Dict[str, Any]:
        """Get memory configuration for current step."""
        if step >= self.warmup_steps:
            # Full memory configuration
            return {
                "enabled": True,
                "capacity": 100000,
                "update_frequency": 1,
                "learning_rate": 0.01,
                "rl_controller": True,
            }

        # Gradual warmup
        progress = step / self.warmup_steps

        return {
            "enabled": True,
            "capacity": int(1000 + progress * 99000),  # 1K to 100K
            "update_frequency": max(1, int(10 * (1 - progress))),  # 10 to 1
            "learning_rate": 0.001 + progress * 0.009,  # 0.001 to 0.01
            "rl_controller": progress > 0.5,  # Enable RL after 50% warmup
        }


# Example usage
if __name__ == "__main__":
    # Create training schedule
    schedule_config = MnemosyneTrainingSchedule(
        total_steps=1_000_000, memory_warmup_steps=50_000, memory_pretrain_ratio=0.15
    )

    scheduler = SmolLMInspiredScheduler(schedule_config)

    # Simulate training
    for i in range(0, 100000, 10000):
        scheduler.current_step = i
        config = scheduler.step()

        print(f"\nStep {i}:")
        print(f"  Phase: {config['phase']}")
        print(f"  Progress: {config['phase_progress']:.1%}")
        print(f"  LR: {config['learning_rate']:.6f}")
        print(f"  Batch Size: {config['batch_size']}")
        print(f"  Data: {list(config['data_mixture'].keys())}")
        print(f"  Special: {list(config['special_config'].keys())}")
