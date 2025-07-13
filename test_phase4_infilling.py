#!/usr/bin/env python3
"""
Test and demonstration script for Phase 4: Advanced Infilling Features.
Shows SEDD's unique capability for arbitrary position generation.
"""

import torch
import torch.nn as nn

from src.models.sedd_infilling import AdvancedInfillingDemo, BayesianInfiller, MiddleOutGenerator
from src.models.sedd_sampling import SEDDSampler


class MockComponents:
    """Mock components for testing infilling without trained models."""

    class ScoreNetwork(nn.Module):
        def __init__(self, vocab_size, hidden_size=32):
            super().__init__()
            self.vocab_size = vocab_size
            self.embedding = nn.Embedding(vocab_size, hidden_size)
            self.time_proj = nn.Linear(1, hidden_size)
            self.output_proj = nn.Linear(hidden_size, vocab_size)

        def forward(self, input_ids, time, attention_mask=None):
            # Simple mock that produces reasonable scores
            emb = self.embedding(input_ids)  # [batch, seq, hidden]
            time_emb = self.time_proj(time.unsqueeze(-1)).unsqueeze(1)  # [batch, 1, hidden]

            hidden = emb + time_emb
            scores = torch.softmax(self.output_proj(hidden), dim=-1)

            # Zero out self-scores
            mask_indices = input_ids.unsqueeze(-1)
            scores = scores.scatter(-1, mask_indices, 0.0)

            return scores

    class TransitionMatrix:
        def __init__(self, vocab_size):
            self.vocab_size = vocab_size

        def get_stationary_distribution(self):
            return torch.ones(self.vocab_size) / self.vocab_size

        def matrix_exponential(self, t):
            # Mock uniform transition
            if t.dim() == 0:
                t = t.unsqueeze(0)
            _ = t.shape[0]  # batch_size not used

            # Simple exponential decay to uniform
            matrices = []
            for t_val in t:
                t_val = t_val.item()
                decay = torch.exp(torch.tensor(-2.0 * t_val))

                # Start identity, move toward uniform
                matrix = torch.eye(self.vocab_size) * decay
                uniform_part = torch.ones(self.vocab_size, self.vocab_size) / self.vocab_size
                matrix += (1 - decay) * uniform_part

                matrices.append(matrix)

            return torch.stack(matrices)


def test_bayesian_infiller():
    """Test the Bayesian infilling component."""
    print("🧠 Testing Bayesian Infiller...")

    vocab_size = 15
    device = torch.device("cpu")

    # Create components
    score_network = MockComponents.ScoreNetwork(vocab_size)
    transition_matrix = MockComponents.TransitionMatrix(vocab_size)

    sampler = SEDDSampler(
        score_network=score_network,
        transition_matrix=transition_matrix,
        vocab_size=vocab_size,
        num_steps=3,  # Small for testing
    )

    infiller = BayesianInfiller(sampler, temperature=1.0)

    # Test sequence with gaps
    sequence = torch.tensor([1, 5, -1, -1, 8, 12, -1])  # -1 represents missing
    mask = sequence == -1  # Positions to fill

    print(f"Original sequence: {sequence}")
    print(f"Positions to fill: {mask.nonzero().flatten()}")

    # Fill the gaps
    completed = infiller.infill_sequence(sequence, mask, num_candidates=3, device=device)

    print(f"Completed sequence: {completed}")

    # Verify filled positions changed
    filled_positions = mask.nonzero().flatten()
    for pos in filled_positions:
        assert completed[pos] != -1, f"Position {pos} should be filled"
        assert 0 <= completed[pos] < vocab_size, f"Position {pos} has invalid token"

    # Verify unfilled positions unchanged
    unchanged_mask = ~mask
    assert torch.equal(completed[unchanged_mask], sequence[unchanged_mask])

    print("✅ Bayesian infiller test passed")


def test_middle_out_generator():
    """Test the middle-out generation component."""
    print("\n🎯 Testing Middle-Out Generator...")

    vocab_size = 12
    device = torch.device("cpu")

    # Create components
    score_network = MockComponents.ScoreNetwork(vocab_size)
    transition_matrix = MockComponents.TransitionMatrix(vocab_size)

    sampler = SEDDSampler(
        score_network=score_network,
        transition_matrix=transition_matrix,
        vocab_size=vocab_size,
        num_steps=2,
    )

    generator = MiddleOutGenerator(sampler)

    # Test expansion from seed
    seed = torch.tensor([3, 7, 11])
    target_length = 10

    print(f"Seed: {seed}")
    print(f"Target length: {target_length}")

    final_seq, trajectory = generator.generate_middle_out(
        seed, target_length, device, expansion_strategy="balanced"
    )

    print(f"Final sequence: {final_seq}")
    print(f"Expansion trajectory ({len(trajectory)} steps):")

    for i, step in enumerate(trajectory):
        print(f"  Step {i}: {step}")

    # Verify properties
    assert len(final_seq) == target_length
    assert torch.all(final_seq >= 0)
    assert torch.all(final_seq < vocab_size)

    # Check that seed appears in final sequence
    seed_found = False
    for i in range(len(final_seq) - len(seed) + 1):
        if torch.equal(final_seq[i : i + len(seed)], seed):
            seed_found = True
            break
    assert seed_found, "Seed should appear in final sequence"

    print("✅ Middle-out generator test passed")


def test_expansion_strategies():
    """Test different expansion strategies."""
    print("\n⚙️ Testing expansion strategies...")

    vocab_size = 8
    device = torch.device("cpu")

    score_network = MockComponents.ScoreNetwork(vocab_size)
    transition_matrix = MockComponents.TransitionMatrix(vocab_size)

    sampler = SEDDSampler(
        score_network=score_network,
        transition_matrix=transition_matrix,
        vocab_size=vocab_size,
        num_steps=2,
    )

    generator = MiddleOutGenerator(sampler)
    seed = torch.tensor([2, 5])
    target_length = 8

    strategies = ["balanced", "left_first", "right_first"]

    for strategy in strategies:
        print(f"  Testing {strategy} strategy...")

        final_seq, trajectory = generator.generate_middle_out(
            seed, target_length, device, expansion_strategy=strategy
        )

        print(f"    Result: {final_seq}")
        assert len(final_seq) == target_length

        # Check trajectory makes sense
        assert len(trajectory) > 1  # Should have multiple steps
        print(f"    ✅ {strategy} strategy works")

    print("✅ All expansion strategies work")


def test_advanced_demo_system():
    """Test the complete advanced demo system."""
    print("\n🎨 Testing Advanced Demo System...")

    vocab_size = 20
    device = torch.device("cpu")

    # Create components
    score_network = MockComponents.ScoreNetwork(vocab_size)
    transition_matrix = MockComponents.TransitionMatrix(vocab_size)

    sampler = SEDDSampler(
        score_network=score_network,
        transition_matrix=transition_matrix,
        vocab_size=vocab_size,
        num_steps=3,
    )

    demo_system = AdvancedInfillingDemo(sampler)

    # Test individual components
    print("  Testing code completion demo...")
    code_results = demo_system.demo_code_completion(device)
    assert "completed" in code_results
    assert len(code_results["completed"]) > 0

    print("  Testing middle-out demo...")
    middle_results = demo_system.demo_middle_out_generation(device)
    assert "final" in middle_results
    assert len(middle_results["trajectory"]) > 1

    print("  Testing arbitrary patterns demo...")
    pattern_results = demo_system.demo_arbitrary_patterns(device)
    assert len(pattern_results) > 0

    print("✅ Advanced demo system test passed")


def test_infilling_edge_cases():
    """Test edge cases and robustness."""
    print("\n🔍 Testing edge cases...")

    vocab_size = 10
    device = torch.device("cpu")

    score_network = MockComponents.ScoreNetwork(vocab_size)
    transition_matrix = MockComponents.TransitionMatrix(vocab_size)

    sampler = SEDDSampler(
        score_network=score_network,
        transition_matrix=transition_matrix,
        vocab_size=vocab_size,
        num_steps=2,
    )

    infiller = BayesianInfiller(sampler)

    # Test case 1: No positions to fill
    sequence1 = torch.tensor([1, 2, 3, 4])
    mask1 = torch.tensor([False, False, False, False])

    result1 = infiller.infill_sequence(sequence1, mask1, device=device)
    assert torch.equal(result1, sequence1), "Should return unchanged sequence"

    # Test case 2: All positions to fill
    sequence2 = torch.tensor([-1, -1, -1])
    mask2 = torch.tensor([True, True, True])

    result2 = infiller.infill_sequence(sequence2, mask2, device=device)
    assert len(result2) == 3
    assert torch.all(result2 >= 0)
    assert torch.all(result2 < vocab_size)

    # Test case 3: Single position to fill
    sequence3 = torch.tensor([5, -1, 7])
    mask3 = torch.tensor([False, True, False])

    result3 = infiller.infill_sequence(sequence3, mask3, device=device)
    assert result3[0] == 5
    assert result3[2] == 7
    assert 0 <= result3[1] < vocab_size

    print("✅ Edge cases test passed")


def test_pattern_variety():
    """Test various infilling patterns."""
    print("\n🔢 Testing pattern variety...")

    vocab_size = 16
    device = torch.device("cpu")

    score_network = MockComponents.ScoreNetwork(vocab_size)
    transition_matrix = MockComponents.TransitionMatrix(vocab_size)

    sampler = SEDDSampler(
        score_network=score_network,
        transition_matrix=transition_matrix,
        vocab_size=vocab_size,
        num_steps=2,
    )

    infiller = BayesianInfiller(sampler)

    patterns = {
        "start_gap": [True, True, False, False, False],
        "end_gap": [False, False, False, True, True],
        "center_hole": [False, False, True, True, False, False],
        "alternating": [True, False, True, False, True],
        "scattered": [True, False, False, True, False, True, False],
    }

    for pattern_name, mask_list in patterns.items():
        print(f"  Testing {pattern_name} pattern...")

        seq_len = len(mask_list)
        sequence = torch.randint(0, vocab_size, (seq_len,))
        mask = torch.tensor(mask_list, dtype=torch.bool)

        # Set masked positions to -1
        original = sequence.clone()
        sequence[mask] = -1

        # Fill the gaps
        result = infiller.infill_sequence(sequence, mask, device=device)

        # Verify result
        assert len(result) == seq_len
        assert torch.all(result >= 0)
        assert torch.all(result < vocab_size)

        # Check that unmasked positions are preserved
        preserved = torch.equal(result[~mask], original[~mask])
        assert preserved, f"Unmasked positions should be preserved in {pattern_name}"

        print(f"    ✅ {pattern_name} pattern works")

    print("✅ Pattern variety test passed")


if __name__ == "__main__":
    print("🧪 Testing Phase 4: Advanced Infilling Features")
    print("=" * 60)

    try:
        test_bayesian_infiller()
        test_middle_out_generator()
        test_expansion_strategies()
        test_advanced_demo_system()
        test_infilling_edge_cases()
        test_pattern_variety()

        print("\n" + "=" * 60)
        print("🎉 ALL PHASE 4 TESTS PASSED!")
        print("✅ Advanced infilling capabilities are working correctly")
        print("🚀 Ready for integration with trained models")

    except Exception as e:
        print(f"\n❌ Phase 4 test failed: {e}")
        import traceback

        traceback.print_exc()
        exit(1)
