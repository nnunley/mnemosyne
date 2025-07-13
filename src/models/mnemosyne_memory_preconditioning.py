"""
Memory Preconditioning for Titans

Implements various strategies to precondition the memory system during training,
so it's ready to learn effectively at test time.
"""

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MemoryPreconditioningConfig:
    """Configuration for memory preconditioning strategies."""

    # Preconditioning strategies
    use_memory_pretraining: bool = True
    use_meta_learning: bool = True
    use_curriculum_learning: bool = True
    use_memory_dropout: bool = True

    # Pretraining settings
    pretrain_memory_size: int = 10000  # Initial memory bank size
    pretrain_tasks: List[str] = None  # Tasks to practice on

    # Meta-learning settings
    inner_learning_rate: float = 0.01  # For MAML-style updates
    meta_learning_rate: float = 0.001
    adaptation_steps: int = 5  # Steps for inner loop

    # Curriculum settings
    curriculum_stages: List[Dict] = None  # Stages of increasing difficulty

    # Memory dropout (for robustness)
    memory_dropout_rate: float = 0.2  # Randomly forget during training
    corruption_rate: float = 0.1  # Corrupt memories to train recovery


class MemoryPretrainingTasks:
    """Generate synthetic tasks for memory pretraining."""

    @staticmethod
    def copy_task(seq_len: int, vocab_size: int, delay: int = 10):
        """
        Generate copy task: Remember and reproduce sequence after delay.
        Tests basic storage and exact recall.
        """
        batch_size = 32

        # Generate random sequence
        source = torch.randint(1, vocab_size, (batch_size, seq_len))

        # Add delay tokens
        delay_tokens = torch.zeros(batch_size, delay, dtype=torch.long)

        # Create input: [source, delay, <copy>]
        copy_token = vocab_size - 1
        input_seq = torch.cat(
            [source, delay_tokens, torch.full((batch_size, 1), copy_token)], dim=1
        )

        # Target: reproduce source after seeing copy token
        target = torch.cat(
            [
                torch.zeros_like(source),  # Don't predict during source
                torch.zeros_like(delay_tokens),  # Don't predict during delay
                torch.zeros(batch_size, 1, dtype=torch.long),  # Don't predict copy token
                source,  # Predict source sequence
            ],
            dim=1,
        )

        return input_seq, target

    @staticmethod
    def associative_recall_task(num_pairs: int, vocab_size: int):
        """
        Generate associative recall: A→B, C→D, then query with A, C.
        Tests pattern learning and flexible recall.
        """
        batch_size = 32
        half_vocab = vocab_size // 2

        # Generate key-value pairs
        keys = torch.randint(1, half_vocab, (batch_size, num_pairs))
        values = torch.randint(half_vocab, vocab_size, (batch_size, num_pairs))

        # Create training sequence: k1, v1, k2, v2, ...
        train_seq = torch.stack([keys, values], dim=2).reshape(batch_size, -1)

        # Create query sequence: random keys
        query_indices = torch.randint(0, num_pairs, (batch_size, num_pairs))
        query_keys = keys.gather(1, query_indices)
        expected_values = values.gather(1, query_indices)

        # Full sequence: [training, separator, queries]
        separator = torch.zeros(batch_size, 1, dtype=torch.long)
        input_seq = torch.cat([train_seq, separator, query_keys], dim=1)

        # Target: predict values for queries
        target = torch.cat(
            [torch.zeros_like(train_seq), torch.zeros_like(separator), expected_values], dim=1
        )

        return input_seq, target

    @staticmethod
    def selective_memory_task(seq_len: int, vocab_size: int, importance_threshold: float = 0.7):
        """
        Generate task where only 'important' tokens should be remembered.
        Tests selective storage based on importance signals.
        """
        batch_size = 32

        # Generate sequence with importance markers
        content = torch.randint(1, vocab_size - 2, (batch_size, seq_len))
        importance = torch.rand(batch_size, seq_len)

        # Mark important tokens with special symbol
        important_marker = vocab_size - 2
        marked_content = content.clone()
        marked_content[importance > importance_threshold] = important_marker

        # Create input with markers
        input_seq = torch.stack([marked_content, content], dim=2).reshape(batch_size, -1)

        # Target: recall only important tokens
        query_token = vocab_size - 1
        query_seq = torch.full((batch_size, 1), query_token)

        important_tokens = content[importance > importance_threshold]

        return input_seq, important_tokens


class MemoryMetaLearner(nn.Module):
    """
    Meta-learning for memory systems - learns how to learn.
    Based on MAML (Model-Agnostic Meta-Learning).
    """

    def __init__(self, memory_module, config: MemoryPreconditioningConfig):
        super().__init__()
        self.memory_module = memory_module
        self.config = config

        # Meta-optimizer
        self.meta_optimizer = torch.optim.Adam(
            memory_module.parameters(), lr=config.meta_learning_rate
        )

    def adapt(
        self,
        support_data: Tuple[torch.Tensor, torch.Tensor],
        query_data: Tuple[torch.Tensor, torch.Tensor],
    ):
        """
        Adapt memory to new task using support set, evaluate on query set.

        Args:
            support_data: (input, target) for adaptation
            query_data: (input, target) for evaluation
        """
        # Clone memory state for inner loop
        adapted_memory = self._clone_memory_state()

        # Inner loop: adapt to support data
        support_input, support_target = support_data
        inner_optimizer = torch.optim.SGD(
            adapted_memory.parameters(), lr=self.config.inner_learning_rate
        )

        for _ in range(self.config.adaptation_steps):
            support_output = adapted_memory(support_input)
            support_loss = F.cross_entropy(
                support_output.reshape(-1, support_output.size(-1)), support_target.reshape(-1)
            )

            inner_optimizer.zero_grad()
            support_loss.backward()
            inner_optimizer.step()

        # Evaluate on query data
        query_input, query_target = query_data
        query_output = adapted_memory(query_input)
        query_loss = F.cross_entropy(
            query_output.reshape(-1, query_output.size(-1)), query_target.reshape(-1)
        )

        return query_loss

    def meta_train_step(self, task_batch: List[Tuple]):
        """
        One meta-training step across multiple tasks.
        """
        meta_losses = []

        for support_data, query_data in task_batch:
            # Adapt and evaluate
            query_loss = self.adapt(support_data, query_data)
            meta_losses.append(query_loss)

        # Meta-update
        meta_loss = torch.stack(meta_losses).mean()

        self.meta_optimizer.zero_grad()
        meta_loss.backward()
        self.meta_optimizer.step()

        return meta_loss.item()

    def _clone_memory_state(self):
        """Clone memory module for inner loop adaptation."""
        # Simplified - in practice would properly clone all state
        return self.memory_module


class CurriculumMemoryTrainer:
    """
    Curriculum learning for memory systems - gradually increase difficulty.
    """

    def __init__(self, config: MemoryPreconditioningConfig):
        self.config = config
        self.current_stage = 0

        # Default curriculum if not specified
        if config.curriculum_stages is None:
            self.stages = [
                {"name": "basic_recall", "seq_len": 10, "delay": 5, "difficulty": 0.2},
                {"name": "medium_recall", "seq_len": 50, "delay": 20, "difficulty": 0.5},
                {"name": "long_recall", "seq_len": 200, "delay": 100, "difficulty": 0.8},
                {"name": "complex_patterns", "seq_len": 500, "delay": 200, "difficulty": 1.0},
            ]
        else:
            self.stages = config.curriculum_stages

    def get_current_task(self, vocab_size: int):
        """Get task appropriate for current curriculum stage."""
        stage = self.stages[self.current_stage]

        if stage["name"] == "basic_recall":
            return MemoryPretrainingTasks.copy_task(
                seq_len=stage["seq_len"], vocab_size=vocab_size, delay=stage["delay"]
            )
        elif stage["name"] in ["medium_recall", "long_recall"]:
            return MemoryPretrainingTasks.associative_recall_task(
                num_pairs=stage["seq_len"] // 2, vocab_size=vocab_size
            )
        else:  # complex_patterns
            return MemoryPretrainingTasks.selective_memory_task(
                seq_len=stage["seq_len"],
                vocab_size=vocab_size,
                importance_threshold=0.8 - stage["difficulty"] * 0.3,
            )

    def should_advance(self, performance: float) -> bool:
        """Check if ready to advance to next stage."""
        threshold = 0.85 - self.stages[self.current_stage]["difficulty"] * 0.1

        if performance > threshold and self.current_stage < len(self.stages) - 1:
            self.current_stage += 1
            return True
        return False


class MemoryRobustnessTrainer:
    """
    Train memory to be robust to forgetting and corruption.
    """

    def __init__(self, config: MemoryPreconditioningConfig):
        self.config = config

    def apply_memory_dropout(self, memory_bank: List, training: bool = True) -> List:
        """Randomly drop memories during training."""
        if not training or not self.config.use_memory_dropout:
            return memory_bank

        # Randomly drop some memories
        keep_prob = 1 - self.config.memory_dropout_rate
        mask = torch.rand(len(memory_bank)) < keep_prob

        return [m for m, keep in zip(memory_bank, mask) if keep]

    def corrupt_memories(self, memory_bank: List, training: bool = True) -> List:
        """Add noise to memories for robustness."""
        if not training or random.random() > self.config.corruption_rate:
            return memory_bank

        corrupted = []
        for memory in memory_bank:
            if isinstance(memory, torch.Tensor) and random.random() < 0.5:
                # Add Gaussian noise
                noise = torch.randn_like(memory) * 0.1
                corrupted.append(memory + noise)
            else:
                corrupted.append(memory)

        return corrupted


class PreconditionedTitansMemory(nn.Module):
    """
    Mnemosyne memory with preconditioning capabilities.
    """

    def __init__(
        self,
        base_memory_module,
        preconditioning_config: MemoryPreconditioningConfig,
        vocab_size: int,
        device: torch.device,
    ):
        super().__init__()
        self.memory = base_memory_module
        self.config = preconditioning_config
        self.vocab_size = vocab_size
        self.device = device

        # Preconditioning components
        if config.use_meta_learning:
            self.meta_learner = MemoryMetaLearner(self.memory, config)

        if config.use_curriculum_learning:
            self.curriculum_trainer = CurriculumMemoryTrainer(config)

        self.robustness_trainer = MemoryRobustnessTrainer(config)

        # Pretrained memory bank
        self.pretrained_memories = []

    def pretrain_memory(self, num_steps: int = 10000):
        """
        Pretrain the memory system on synthetic tasks.
        """
        print("🧠 Preconditioning memory system...")

        for step in range(num_steps):
            # Get task from curriculum
            if self.config.use_curriculum_learning:
                input_seq, target = self.curriculum_trainer.get_current_task(self.vocab_size)
            else:
                # Default to copy task
                input_seq, target = MemoryPretrainingTasks.copy_task(50, self.vocab_size)

            # Forward pass through memory system
            # (Implementation depends on base memory module interface)
            loss = self._train_on_task(input_seq, target)

            # Meta-learning step
            if self.config.use_meta_learning and step % 100 == 0:
                # Create task batch for meta-learning
                task_batch = [
                    (
                        MemoryPretrainingTasks.copy_task(20, self.vocab_size),
                        MemoryPretrainingTasks.copy_task(20, self.vocab_size),
                    )
                    for _ in range(4)
                ]
                meta_loss = self.meta_learner.meta_train_step(task_batch)

            # Check curriculum advancement
            if self.config.use_curriculum_learning and step % 500 == 0:
                performance = self._evaluate_performance()
                if self.curriculum_trainer.should_advance(performance):
                    print(f"📈 Advanced to stage {self.curriculum_trainer.current_stage}")

            if step % 1000 == 0:
                print(f"Step {step}: Loss = {loss:.4f}")

        print("✅ Memory preconditioning complete!")

    def _train_on_task(self, input_seq: torch.Tensor, target: torch.Tensor) -> float:
        """Train memory on a specific task."""
        # This would integrate with the actual memory module
        # Simplified placeholder
        return torch.rand(1).item()

    def _evaluate_performance(self) -> float:
        """Evaluate current memory performance."""
        # Placeholder - would run evaluation tasks
        return torch.rand(1).item() * 0.5 + 0.5  # Random between 0.5 and 1.0

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        """Forward pass with robustness training."""
        # Apply memory dropout/corruption during training
        if training:
            self.memory.memory_bank = self.robustness_trainer.apply_memory_dropout(
                self.memory.memory_bank, training
            )
            self.memory.memory_bank = self.robustness_trainer.corrupt_memories(
                self.memory.memory_bank, training
            )

        # Normal forward pass
        return self.memory(x)


# Example usage
if __name__ == "__main__":
    config = MemoryPreconditioningConfig(
        use_memory_pretraining=True,
        use_meta_learning=True,
        use_curriculum_learning=True,
        use_memory_dropout=True,
        memory_dropout_rate=0.2,
    )

    # Mock base memory module
    class MockMemory(nn.Module):
        def __init__(self):
            super().__init__()
            self.memory_bank = []
            self.projection = nn.Linear(768, 768)

        def forward(self, x):
            return self.projection(x)

    base_memory = MockMemory()

    # Create preconditioned memory
    preconditioned = PreconditionedTitansMemory(
        base_memory_module=base_memory,
        preconditioning_config=config,
        vocab_size=50000,
        device=torch.device("cpu"),
    )

    # Pretrain the memory
    # preconditioned.pretrain_memory(num_steps=100)

    print("Memory preconditioning strategies configured!")
