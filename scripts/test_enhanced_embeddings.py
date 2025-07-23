#!/usr/bin/env python3
"""
Quick test script for enhanced embeddings functionality.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch
from transformers import GPT2Config, GPT2Model

from src.models.sedd_model import SEDDConfig, SEDDModel
from src.models.sedd_enhanced_embeddings import (
    TimeAdaptiveEmbedding,
    EnhancedConcreteScoreNetwork,
    create_enhanced_sedd_model,
    SEDDEnhancedConfig,
)


def test_time_adaptive_embedding():
    """Test time-adaptive embedding layer."""
    print("Testing TimeAdaptiveEmbedding...")
    
    vocab_size = 1000
    hidden_size = 128
    batch_size = 2
    seq_len = 10
    
    # Create embedding layer
    embed_layer = TimeAdaptiveEmbedding(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        time_embed_dim=64,
        dropout=0.1,
        diffusion_dropout=0.15,
    )
    
    # Test inputs
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    timesteps = torch.rand(batch_size)
    
    # Forward pass
    embeddings = embed_layer(input_ids, timesteps)
    
    print(f"Input shape: {input_ids.shape}")
    print(f"Timesteps shape: {timesteps.shape}")
    print(f"Output shape: {embeddings.shape}")
    print(f"Output range: [{embeddings.min().item():.3f}, {embeddings.max().item():.3f}]")
    
    # Test with different timesteps
    early_time = torch.ones(batch_size) * 0.9  # High noise
    late_time = torch.ones(batch_size) * 0.1   # Low noise
    
    early_embeds = embed_layer(input_ids, early_time)
    late_embeds = embed_layer(input_ids, late_time)
    
    # Embeddings should be different for different timesteps
    diff = (early_embeds - late_embeds).abs().mean()
    print(f"Embedding difference between timesteps: {diff.item():.4f}")
    
    assert embeddings.shape == (batch_size, seq_len, hidden_size)
    assert diff > 0, "Embeddings should vary with timestep"
    
    print("✓ TimeAdaptiveEmbedding test passed!\n")


def test_enhanced_score_network():
    """Test enhanced concrete score network."""
    print("Testing EnhancedConcreteScoreNetwork...")
    
    vocab_size = 1000
    hidden_size = 128
    batch_size = 2
    seq_len = 10
    
    # Create backbone
    config = GPT2Config(
        vocab_size=vocab_size,
        n_embd=hidden_size,
        n_layer=2,
        n_head=4,
    )
    backbone = GPT2Model(config)
    
    # Create enhanced score network
    score_net = EnhancedConcreteScoreNetwork(
        backbone=backbone,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        time_embed_dim=64,
        dropout=0.1,
        use_time_adaptive_embeddings=True,
        diffusion_dropout=0.15,
    )
    
    # Test inputs
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    timesteps = torch.rand(batch_size)
    
    # Forward pass
    scores = score_net(input_ids, timesteps)
    
    print(f"Input shape: {input_ids.shape}")
    print(f"Scores shape: {scores.shape}")
    print(f"Scores range: [{scores.min().item():.3f}, {scores.max().item():.3f}]")
    
    # Check that scores are positive (due to Softplus)
    assert scores.min() >= 0, "Scores should be non-negative"
    
    # Check that self-transitions are masked
    for b in range(batch_size):
        for s in range(seq_len):
            token_id = input_ids[b, s].item()
            assert scores[b, s, token_id] == 0, f"Self-transition score should be 0 at position ({b}, {s})"
    
    print("✓ EnhancedConcreteScoreNetwork test passed!\n")


def test_enhanced_sedd_model():
    """Test full enhanced SEDD model."""
    print("Testing Enhanced SEDD Model...")
    
    # Create base config
    base_config = SEDDConfig(
        vocab_size=1000,
        hidden_size=128,
        num_layers=2,
        num_heads=4,
    )
    
    # Create base model
    base_model = SEDDModel(base_config)
    
    # Create enhanced config
    enhanced_config = SEDDEnhancedConfig(
        base_config=base_config.__dict__,
        use_time_adaptive_embeddings=True,
        freeze_base_embeddings=False,
        diffusion_dropout=0.15,
    )
    
    # Enhance the model
    enhanced_model = create_enhanced_sedd_model(base_model, enhanced_config)
    
    # Test forward pass
    batch_size = 2
    seq_len = 10
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    
    outputs = enhanced_model(input_ids, return_dict=True)
    
    print(f"Loss: {outputs['loss'].item():.4f}")
    print(f"Scores shape: {outputs['scores'].shape}")
    
    # Test generation
    generated = enhanced_model.generate(max_length=20, num_samples=2, return_dict=True)
    print(f"Generated shape: {generated['sequences'].shape}")
    
    print("✓ Enhanced SEDD Model test passed!\n")


def test_embedding_comparison():
    """Compare embeddings from standard vs enhanced model."""
    print("Comparing Standard vs Enhanced Embeddings...")
    
    vocab_size = 1000
    hidden_size = 128
    batch_size = 2
    seq_len = 10
    
    # Create standard embedding
    standard_embed = torch.nn.Embedding(vocab_size, hidden_size)
    
    # Create enhanced embedding
    enhanced_embed = TimeAdaptiveEmbedding(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        time_embed_dim=64,
    )
    
    # Initialize enhanced with same weights
    enhanced_embed.initialize_from_pretrained(standard_embed.weight)
    
    # Test inputs
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    timesteps = torch.ones(batch_size) * 0.5  # Middle timestep
    
    # Get embeddings
    standard_out = standard_embed(input_ids)
    enhanced_out = enhanced_embed(input_ids, timesteps)
    
    # Compare
    base_diff = (enhanced_embed.base_embeddings(input_ids) - standard_out).abs().mean()
    total_diff = (enhanced_out - standard_out).abs().mean()
    
    print(f"Base embedding difference: {base_diff.item():.6f} (should be ~0)")
    print(f"Enhanced embedding difference: {total_diff.item():.4f} (should be > 0)")
    print(f"Relative change: {(total_diff / standard_out.abs().mean()).item():.2%}")
    
    assert base_diff < 1e-5, "Base embeddings should match"
    assert total_diff > 0.01, "Enhanced embeddings should differ from standard"
    
    print("✓ Embedding comparison test passed!\n")


def main():
    """Run all tests."""
    print("="*60)
    print("Enhanced Embeddings Test Suite")
    print("="*60)
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    
    # Run tests
    test_time_adaptive_embedding()
    test_enhanced_score_network()
    test_enhanced_sedd_model()
    test_embedding_comparison()
    
    print("="*60)
    print("All tests passed! ✅")
    print("Enhanced embeddings are ready for experimentation.")
    print("="*60)


if __name__ == "__main__":
    main()