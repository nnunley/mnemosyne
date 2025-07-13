"""
Unit tests for Mnemosyne memory system.

Tests cover:
- Neural memory bank operations
- Test-time learning
- RL memory controller
- Memory preconditioning
- Hierarchical memory
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.mnemosyne_memory_integrated import (
    HierarchicalTitansMemory,
    IntegratedTitansConfig,
    NeuralMemoryBank,
    MnemosyneMemoryLayer,
    create_titans_memory_layer,
)
from src.models.mnemosyne_memory_preconditioning import (
    CurriculumMemoryTrainer,
    MemoryMetaLearner,
    MemoryPreconditioningConfig,
    MemoryPretrainingTasks,
    MemoryRobustnessTrainer,
    PreconditionedTitansMemory,
)
from src.models.mnemosyne_rl_memory import (
    MemoryPolicyNetwork,
    MemoryStateEncoder,
    ReplayBuffer,
    RLMemoryConfig,
    RLMemoryController,
    MnemosyneMemoryWithRL,
)


class TestIntegratedTitansConfig:
    """Test Titans configuration."""

    def test_default_config(self):
        """Test default configuration values."""
        config = IntegratedTitansConfig()

        assert config.memory_capacity == 100000
        assert config.memory_dim == 768
        assert config.enable_test_time_learning is True
        assert config.use_rl_controller is False

    def test_config_with_rl(self):
        """Test configuration with RL enabled."""
        config = IntegratedTitansConfig(use_rl_controller=True)

        assert config.use_rl_controller is True
        assert config.rl_config is not None
        assert config.rl_config.use_rl_memory_controller is True

    def test_custom_config(self):
        """Test custom configuration."""
        rl_config = RLMemoryConfig(
            use_rl_memory_controller=True, storage_cost=-0.02, recall_reward=2.0
        )

        config = IntegratedTitansConfig(
            memory_capacity=50000, use_rl_controller=True, rl_config=rl_config
        )

        assert config.memory_capacity == 50000
        assert config.rl_config.storage_cost == -0.02
        assert config.rl_config.recall_reward == 2.0


class TestNeuralMemoryBank:
    """Test neural memory bank functionality."""

    @pytest.fixture
    def memory_bank(self):
        """Create memory bank for testing."""
        config = IntegratedTitansConfig(
            memory_capacity=100, memory_dim=128, use_compressed_memory=False
        )
        return NeuralMemoryBank(config)

    def test_initialization(self, memory_bank):
        """Test memory bank initialization."""
        assert memory_bank.memory_keys.shape == (0, 128)
        assert memory_bank.memory_values.shape == (0, 128)
        assert memory_bank.current_timestep.item() == 0

    def test_add_memory(self, memory_bank):
        """Test adding memories."""
        key = torch.randn(128)
        value = torch.randn(128)

        memory_bank.add_memory(key, value, importance=0.8)

        assert len(memory_bank.memory_keys) == 1
        assert len(memory_bank.memory_values) == 1
        assert memory_bank.memory_importance[0].item() == 0.8

    def test_query_empty_memory(self, memory_bank):
        """Test querying empty memory bank."""
        queries = torch.randn(2, 10, 128)

        retrieved, weights = memory_bank.query_memory(queries, k=5)

        assert retrieved.shape == (2, 10, 5, 128)
        assert weights.shape == (2, 10, 5)
        assert retrieved.sum().item() == 0  # Should be zeros

    def test_query_memory(self, memory_bank):
        """Test querying populated memory bank."""
        # Add some memories
        for i in range(10):
            key = torch.randn(128)
            value = torch.randn(128) * (i + 1)  # Different values
            memory_bank.add_memory(key, value, importance=0.5 + i * 0.05)
            memory_bank.step()

        queries = torch.randn(2, 5, 128)
        retrieved, weights = memory_bank.query_memory(queries, k=3)

        assert retrieved.shape == (2, 5, 3, 128)
        assert weights.shape == (2, 5, 3)
        assert weights.sum(dim=-1).allclose(torch.ones(2, 5))  # Normalized

    def test_memory_capacity_limit(self, memory_bank):
        """Test memory consolidation when capacity exceeded."""
        # Fill beyond capacity
        for i in range(150):
            key = torch.randn(128)
            value = torch.randn(128)
            memory_bank.add_memory(key, value, importance=torch.rand(1).item())

        # Should have consolidated to 90% of capacity
        assert len(memory_bank.memory_keys) == 90

    def test_test_time_update(self, memory_bank):
        """Test test-time learning updates."""
        # Add initial memory
        memory_bank.add_memory(torch.randn(128), torch.randn(128))

        # Initialize optimizer
        hidden_states = torch.randn(2, 10, 128)
        memory_bank.update_at_test_time(hidden_states)

        assert memory_bank.test_time_optimizer is not None

    def test_temporal_decay(self, memory_bank):
        """Test that older memories have lower scores."""
        # Add memories at different times
        old_memory = torch.randn(128)
        memory_bank.add_memory(old_memory, old_memory, importance=1.0)

        # Advance time
        for _ in range(100):
            memory_bank.step()

        new_memory = torch.randn(128)
        memory_bank.add_memory(new_memory, new_memory, importance=1.0)

        # Query should prefer newer memory despite equal importance
        query = new_memory.unsqueeze(0).unsqueeze(0)
        _, weights = memory_bank.query_memory(query, k=2)

        # Newer memory (index 1) should have higher weight
        assert weights[0, 0, 1] > weights[0, 0, 0]


class TestTitansMemoryLayer:
    """Test Mnemosyne memory layer integration."""

    @pytest.fixture
    def memory_layer(self):
        """Create memory layer for testing."""
        config = IntegratedTitansConfig(
            memory_capacity=100, memory_dim=256, memory_heads=8, memory_threshold=0.3
        )
        return MnemosyneMemoryLayer(config)

    def test_forward_pass(self, memory_layer):
        """Test memory layer forward pass."""
        batch_size, seq_len, hidden_dim = 2, 32, 256
        hidden_states = torch.randn(batch_size, seq_len, hidden_dim)

        output = memory_layer(hidden_states, training=True)

        assert "hidden_states" in output
        assert output["hidden_states"].shape == hidden_states.shape

    def test_forward_with_memory_info(self, memory_layer):
        """Test forward pass with memory info returned."""
        hidden_states = torch.randn(2, 32, 256)

        output = memory_layer(hidden_states, training=True, return_memory_info=True)

        assert "memory_info" in output
        assert "num_memories" in output["memory_info"]
        assert "avg_surprise" in output["memory_info"]
        assert "memory_usage" in output["memory_info"]

    def test_surprise_based_storage(self, memory_layer):
        """Test that high surprise inputs are stored."""
        # Create input with varying surprise
        hidden_states = torch.randn(1, 10, 256)

        # Run multiple times
        for _ in range(5):
            output = memory_layer(hidden_states, training=True, return_memory_info=True)

        # Should have stored some memories
        assert output["memory_info"]["num_memories"] > 0

    def test_memory_gating(self, memory_layer):
        """Test memory gating mechanism."""
        hidden_states = torch.randn(2, 32, 256)

        # Add some memories first
        for _ in range(5):
            memory_layer.memory_bank.add_memory(torch.randn(256), torch.randn(256))

        output = memory_layer(hidden_states, training=False)

        # Output should be different from input due to memory integration
        assert not torch.allclose(output["hidden_states"], hidden_states)


class TestRLMemoryController:
    """Test RL-based memory controller."""

    @pytest.fixture
    def rl_controller(self):
        """Create RL controller for testing."""
        config = RLMemoryConfig(
            use_rl_memory_controller=True,
            memory_actions=["store", "skip", "consolidate"],
            batch_size=4,
            update_frequency=5,
        )
        return RLMemoryController(config, hidden_dim=128, device=torch.device("cpu"))

    def test_initialization(self, rl_controller):
        """Test RL controller initialization."""
        assert rl_controller.config.use_rl_memory_controller is True
        assert hasattr(rl_controller, "state_encoder")
        assert hasattr(rl_controller, "policy_network")
        assert hasattr(rl_controller, "replay_buffer")

    def test_decide_action(self, rl_controller):
        """Test action decision making."""
        hidden_state = torch.randn(2, 10, 128)
        surprise_score = torch.tensor(0.7)
        memory_stats = {
            "usage_ratio": torch.tensor(0.5),
            "recent_recall_rate": torch.tensor(0.8),
            "avg_memory_age": torch.tensor(50.0),
            "semantic_diversity": torch.tensor(0.6),
            "time_since_last_store": torch.tensor(10.0),
        }

        action, importance, info = rl_controller.decide(
            hidden_state, surprise_score, memory_stats, training=True
        )

        assert action in ["store", "skip", "consolidate"]
        assert 0 <= importance <= 1
        assert "action_probs" in info
        assert "value_estimate" in info

    def test_experience_replay(self, rl_controller):
        """Test experience replay mechanism."""
        # Generate some experiences
        for i in range(10):
            hidden_state = torch.randn(1, 5, 128)
            surprise = torch.rand(1)
            memory_stats = {
                "usage_ratio": torch.rand(1),
                "recent_recall_rate": torch.rand(1),
                "avg_memory_age": torch.rand(1) * 100,
                "semantic_diversity": torch.rand(1),
                "time_since_last_store": torch.rand(1) * 20,
            }

            action, _, _ = rl_controller.decide(hidden_state, surprise, memory_stats, training=True)

            # Register outcome
            rl_controller.register_outcome(
                decision_timestamp=i,
                outcome={"memory_recalled": i % 2 == 0, "recall_utility": torch.rand(1).item()},
            )

        # Check replay buffer
        assert len(rl_controller.replay_buffer) > 0

    def test_policy_update(self, rl_controller):
        """Test policy network updates."""
        # Fill replay buffer
        for i in range(20):
            exp = {
                "state": torch.randn(256),
                "action": i % 3,
                "action_logits": torch.randn(3),
                "value": torch.randn(1),
                "reward": torch.randn(1).item(),
            }
            rl_controller.replay_buffer.push(exp)

        # Trigger update
        rl_controller._update_policy()

        # Should complete without errors
        assert True


class TestMemoryPreconditioning:
    """Test memory preconditioning strategies."""

    def test_copy_task(self):
        """Test copy task generation."""
        seq_len, vocab_size, delay = 10, 100, 5

        input_seq, target = MemoryPretrainingTasks.copy_task(seq_len, vocab_size, delay)

        assert input_seq.shape == (32, seq_len + delay + 1)
        assert target.shape == (32, seq_len + delay + 1 + seq_len)

    def test_associative_recall_task(self):
        """Test associative recall task."""
        num_pairs, vocab_size = 5, 100

        input_seq, target = MemoryPretrainingTasks.associative_recall_task(num_pairs, vocab_size)

        # Check shapes
        assert input_seq.shape[0] == 32  # batch size
        assert target.shape[0] == 32

    def test_selective_memory_task(self):
        """Test selective memory task."""
        seq_len, vocab_size = 20, 100

        input_seq, important_tokens = MemoryPretrainingTasks.selective_memory_task(
            seq_len, vocab_size, importance_threshold=0.7
        )

        assert input_seq.shape == (32, seq_len * 2)

    def test_curriculum_trainer(self):
        """Test curriculum memory trainer."""
        config = MemoryPreconditioningConfig(use_curriculum_learning=True)
        trainer = CurriculumMemoryTrainer(config)

        # Check stage progression
        assert trainer.current_stage == 0

        # Should advance with high performance
        advanced = trainer.should_advance(performance=0.9)
        assert advanced is True
        assert trainer.current_stage == 1

        # Get task for current stage
        task = trainer.get_current_task(vocab_size=1000)
        assert task is not None

    def test_memory_robustness(self):
        """Test memory robustness training."""
        config = MemoryPreconditioningConfig(use_memory_dropout=True, memory_dropout_rate=0.3)
        trainer = MemoryRobustnessTrainer(config)

        # Test dropout
        memory_bank = [torch.randn(128) for _ in range(10)]
        dropped = trainer.apply_memory_dropout(memory_bank, training=True)

        assert len(dropped) < len(memory_bank)  # Some should be dropped

        # Test corruption
        corrupted = trainer.corrupt_memories(memory_bank, training=True)
        assert len(corrupted) == len(memory_bank)


class TestHierarchicalMemory:
    """Test hierarchical memory system."""

    @pytest.fixture
    def hierarchical_memory(self):
        """Create hierarchical memory for testing."""
        config = IntegratedTitansConfig(
            memory_dim=128, use_hierarchical_memory=True, hierarchy_levels=3
        )
        return HierarchicalTitansMemory(config)

    def test_initialization(self, hierarchical_memory):
        """Test hierarchical memory initialization."""
        assert len(hierarchical_memory.memory_layers) == 3
        assert hasattr(hierarchical_memory, "aggregator")

    def test_forward_pass(self, hierarchical_memory):
        """Test hierarchical memory forward pass."""
        hidden_states = torch.randn(2, 32, 128)

        output = hierarchical_memory(hidden_states, training=True, return_memory_info=True)

        assert output["hidden_states"].shape == hidden_states.shape
        assert "levels" in output["memory_info"]
        assert len(output["memory_info"]["levels"]) == 3

    def test_memory_capacity_scaling(self, hierarchical_memory):
        """Test that memory capacity scales across levels."""
        capacities = [layer.config.memory_capacity for layer in hierarchical_memory.memory_layers]

        # Each level should have half the capacity of the previous
        assert capacities[1] == capacities[0] // 2
        assert capacities[2] == capacities[1] // 2


class TestFactoryFunctions:
    """Test factory functions for easy integration."""

    def test_create_basic_memory(self):
        """Test creating basic memory layer."""
        memory = create_titans_memory_layer(
            memory_dim=256, use_rl=False, enable_test_time=True, hierarchical=False
        )

        assert isinstance(memory, MnemosyneMemoryLayer)
        assert memory.config.memory_dim == 256

    def test_create_rl_memory(self):
        """Test creating memory with RL controller."""
        memory = create_titans_memory_layer(memory_dim=256, use_rl=True, enable_test_time=True)

        assert memory.rl_controller is not None

    def test_create_hierarchical_memory(self):
        """Test creating hierarchical memory."""
        memory = create_titans_memory_layer(memory_dim=512, hierarchical=True)

        assert isinstance(memory, HierarchicalTitansMemory)


class TestMemoryIntegrationScenarios:
    """Test realistic memory integration scenarios."""

    def test_long_sequence_memory(self):
        """Test memory with long sequences."""
        memory_layer = create_titans_memory_layer(memory_dim=256, enable_test_time=True)

        # Process long sequence in chunks
        chunk_size = 128
        num_chunks = 10

        for i in range(num_chunks):
            chunk = torch.randn(1, chunk_size, 256)
            output = memory_layer(chunk, training=True, return_memory_info=True)

        # Should have accumulated memories
        assert output["memory_info"]["num_memories"] > 0

    def test_memory_with_different_batch_sizes(self):
        """Test memory with varying batch sizes."""
        memory_layer = create_titans_memory_layer(memory_dim=128)

        batch_sizes = [1, 4, 8, 16]

        for bs in batch_sizes:
            hidden = torch.randn(bs, 64, 128)
            output = memory_layer(hidden)

            assert output["hidden_states"].shape[0] == bs

    @pytest.mark.slow
    def test_memory_performance(self):
        """Test memory performance with large capacity."""
        import time

        config = IntegratedTitansConfig(
            memory_capacity=10000, memory_dim=768, use_compressed_memory=True
        )
        memory_layer = MnemosyneMemoryLayer(config)

        # Fill memory
        for _ in range(100):
            memory_layer.memory_bank.add_memory(torch.randn(768), torch.randn(768))

        # Time query
        queries = torch.randn(4, 128, 768)

        start = time.time()
        output = memory_layer(queries)
        end = time.time()

        # Should be reasonably fast (< 100ms)
        assert (end - start) < 0.1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
