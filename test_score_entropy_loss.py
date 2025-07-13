#!/usr/bin/env python3
"""
Test script for Score Entropy Loss implementation.
This validates the SEDD loss functions.
"""

import torch
import torch.nn.functional as F

from src.models.sedd_losses import ConcreteScoreNetwork, ScoreEntropyLoss, create_sedd_loss


def test_score_entropy_loss():
    """Test basic score entropy loss computation."""
    print("Testing Score Entropy Loss...")

    vocab_size = 20
    batch_size, seq_len = 3, 8

    # Create loss function
    loss_fn = ScoreEntropyLoss(vocab_size=vocab_size)

    # Mock data
    score_pred = torch.rand(batch_size, seq_len, vocab_size) + 0.1
    x_noisy = torch.randint(0, vocab_size, (batch_size, seq_len))
    x_clean = torch.randint(0, vocab_size, (batch_size, seq_len))

    # Create valid transition probabilities (should sum to 1)
    transition_probs = torch.rand(batch_size, seq_len, vocab_size)
    transition_probs = F.softmax(transition_probs, dim=-1)

    print(f"Score predictions shape: {score_pred.shape}")
    print(f"Transition probs sum check: {transition_probs.sum(dim=-1).mean():.4f} (should be ~1.0)")

    # Compute loss
    loss = loss_fn(score_pred, x_noisy, x_clean, transition_probs)
    print(f"Score entropy loss: {loss.item():.4f}")

    # Loss should be non-negative
    assert loss >= 0, f"Loss should be non-negative, got {loss}"

    # Test with mask
    mask = torch.ones(batch_size, seq_len)
    mask[:, -2:] = 0  # Mask last 2 tokens

    loss_masked = loss_fn(score_pred, x_noisy, x_clean, transition_probs, mask)
    print(f"Masked loss: {loss_masked.item():.4f}")

    print("✅ Score entropy loss test passed")


def test_target_ratio_computation():
    """Test computation of target probability ratios."""
    print("\nTesting target ratio computation...")

    vocab_size = 5
    batch_size, seq_len = 2, 3

    loss_fn = ScoreEntropyLoss(vocab_size=vocab_size)

    # Simple test case
    x_noisy = torch.tensor([[1, 2, 0], [3, 1, 4]])
    x_clean = torch.tensor([[0, 1, 2], [2, 3, 0]])

    # Create transition probabilities where clean->noisy has known probs
    transition_probs = torch.zeros(batch_size, seq_len, vocab_size)

    # For position [0,0]: clean=0, noisy=1, so p(1|0) = 0.3, p(others|0) = 0.2/0.2/0.2/0.1
    transition_probs[0, 0] = torch.tensor([0.1, 0.3, 0.2, 0.2, 0.2])
    transition_probs[0, 1] = torch.tensor([0.2, 0.4, 0.1, 0.15, 0.15])
    transition_probs[0, 2] = torch.tensor([0.1, 0.1, 0.6, 0.1, 0.1])

    transition_probs[1, 0] = torch.tensor([0.15, 0.15, 0.4, 0.2, 0.1])
    transition_probs[1, 1] = torch.tensor([0.1, 0.3, 0.1, 0.4, 0.1])
    transition_probs[1, 2] = torch.tensor([0.5, 0.1, 0.1, 0.1, 0.2])

    ratios = loss_fn._compute_target_ratios(x_noisy, x_clean, transition_probs)
    print(f"Target ratios shape: {ratios.shape}")
    print(f"Example ratios at [0,0]: {ratios[0, 0]}")

    # Check that ratios are computed correctly
    # For [0,0]: p(all_tokens|clean=0) / p(noisy=1|clean=0)
    expected_ratio_00 = (
        transition_probs[0, 0] / transition_probs[0, 0, 1]
    )  # [0.1, 0.3, 0.2, 0.2, 0.2] / 0.3
    print(f"Expected ratios at [0,0]: {expected_ratio_00}")

    assert torch.allclose(ratios[0, 0], expected_ratio_00, atol=1e-6)

    print("✅ Target ratio computation test passed")


def test_k_function():
    """Test the K function K(a) = a(log(a) - 1)."""
    print("\nTesting K function...")

    loss_fn = ScoreEntropyLoss(vocab_size=10)

    # Test specific values
    a_vals = torch.tensor([0.1, 0.5, 1.0, 2.0, 10.0])
    k_vals = loss_fn._k_function(a_vals)

    print(f"a values: {a_vals}")
    print(f"K(a) values: {k_vals}")

    # K(1) should be 1*(log(1) - 1) = 1*(0 - 1) = -1
    assert abs(k_vals[2].item() - (-1.0)) < 1e-6

    # K function should have minimum at a = 1/e ≈ 0.368
    # For a > 1/e, K should be increasing
    # Let's just check that K(10) > K(2) > K(1)
    assert k_vals[4] > k_vals[3]  # K(10) > K(2)
    assert k_vals[3] > k_vals[2]  # K(2) > K(1)

    print("✅ K function test passed")


def test_loss_factory():
    """Test loss factory function."""
    print("\nTesting loss factory...")

    vocab_size = 15

    # Test score entropy loss creation
    loss1 = create_sedd_loss(vocab_size, "score_entropy")
    assert isinstance(loss1, ScoreEntropyLoss)

    # Test DWDSE loss creation
    loss2 = create_sedd_loss(vocab_size, "dwdse", num_timesteps=100)
    print(f"DWDSE loss type: {type(loss2)}")

    print("✅ Loss factory test passed")


def test_gradient_flow():
    """Test that gradients flow through the loss."""
    print("\nTesting gradient flow...")

    vocab_size = 10
    batch_size, seq_len = 2, 4

    # Create loss function
    loss_fn = ScoreEntropyLoss(vocab_size=vocab_size)

    # Create learnable score predictions
    score_pred = torch.rand(batch_size, seq_len, vocab_size, requires_grad=True)
    x_noisy = torch.randint(0, vocab_size, (batch_size, seq_len))
    x_clean = torch.randint(0, vocab_size, (batch_size, seq_len))

    transition_probs = torch.rand(batch_size, seq_len, vocab_size)
    transition_probs = F.softmax(transition_probs, dim=-1)

    # Forward pass
    loss = loss_fn(score_pred, x_noisy, x_clean, transition_probs)

    # Backward pass
    loss.backward()

    # Check gradients exist
    assert score_pred.grad is not None
    assert score_pred.grad.shape == score_pred.shape

    # Gradients should not be all zeros
    assert score_pred.grad.abs().sum() > 0

    print(f"Gradient magnitude: {score_pred.grad.abs().mean():.6f}")
    print("✅ Gradient flow test passed")


def test_concrete_score_network():
    """Test the concrete score network."""
    print("\nTesting Concrete Score Network...")

    # Create a simple backbone (just for testing)
    vocab_size = 100
    hidden_size = 64
    batch_size, seq_len = 2, 6

    class MockBackbone(torch.nn.Module):
        def __init__(self, vocab_size, hidden_size):
            super().__init__()
            self.embedding = torch.nn.Embedding(vocab_size, hidden_size)
            self.norm = torch.nn.LayerNorm(hidden_size)

        def forward(self, input_ids, attention_mask=None):
            class Output:
                def __init__(self, hidden_states):
                    self.last_hidden_state = hidden_states

            embeddings = self.embedding(input_ids)
            hidden_states = self.norm(embeddings)
            return Output(hidden_states)

    backbone = MockBackbone(vocab_size, hidden_size)
    score_net = ConcreteScoreNetwork(
        backbone=backbone, vocab_size=vocab_size, hidden_size=hidden_size
    )

    # Test forward pass
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    time = torch.rand(batch_size)

    scores = score_net(input_ids, time)

    print(f"Score network input shape: {input_ids.shape}")
    print(f"Score network output shape: {scores.shape}")
    print(f"Score range: [{scores.min():.4f}, {scores.max():.4f}]")

    # Check output properties
    assert scores.shape == (batch_size, seq_len, vocab_size)
    assert torch.all(scores >= 0)  # Should be non-negative (using Softplus)

    # Check that scores for current tokens are zero
    for b in range(batch_size):
        for s in range(seq_len):
            current_token = input_ids[b, s].item()
            assert scores[b, s, current_token].item() == 0.0

    print("✅ Concrete score network test passed")


if __name__ == "__main__":
    print("🧪 Testing SEDD Score Entropy Loss Implementation\n")

    try:
        test_score_entropy_loss()
        test_target_ratio_computation()
        test_k_function()
        test_loss_factory()
        test_gradient_flow()
        test_concrete_score_network()

        print("\n🎉 All loss function tests passed!")
        print("✅ Phase 2 implementation is ready for integration")

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback

        traceback.print_exc()
        exit(1)
