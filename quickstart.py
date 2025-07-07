#!/usr/bin/env python3
"""
Hermes Diffusion Model - Quick Start Demo
Minimal example showing model creation and basic functionality.
"""

import torch
import numpy as np
from src.config import ModelConfig, TrainingConfig
from src.models.mercury import MercuryModel
from src.training.trainer import MercuryTrainer


def quickstart_demo():
    """Quick demonstration of Hermes model creation and basic functionality."""
    
    print("🔥 Hermes Diffusion Model - Quick Start Demo")
    print("=" * 60)
    print("This demo shows model creation and CLI usage.")
    print("For full training, use the Hermes CLI interface.")
    print()
    
    # Very small config for quick demo
    config = ModelConfig(
        vocab_size=1000,   # Tiny vocab for speed
        d_model=64,        # Small model
        num_layers=2,      # Just 2 layers  
        num_heads=4,       # 4 attention heads
        max_seq_len=32,    # Short sequences
        timesteps=10,      # Very few diffusion steps
        schedule_type="cosine",
        dropout=0.1,
    )
    
    print(f"📊 Demo Configuration:")
    print(f"   • Model parameters: ~{estimate_params(config):,}")
    print(f"   • Vocabulary size: {config.vocab_size}")
    print(f"   • Sequence length: {config.max_seq_len}")
    print(f"   • Diffusion steps: {config.timesteps}")
    
    # Create model directly
    print(f"\n🧠 Creating model...")
    try:
        model = MercuryModel(config=config)
        actual_params = sum(p.numel() for p in model.parameters())
        print(f"   ✅ Model created: {actual_params:,} parameters")
        
        # Test model forward pass
        print(f"\n🧪 Testing model forward pass...")
        batch_size = 2
        seq_len = 16
        
        # Create dummy input
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        timesteps = torch.randint(0, config.timesteps, (batch_size,))
        
        with torch.no_grad():
            output = model(input_ids, timesteps)
            print(f"   ✅ Forward pass successful!")
            print(f"   Input shape: {input_ids.shape}")
            print(f"   Output shape: {output.shape}")
            print(f"   Output range: {output.min().item():.3f} to {output.max().item():.3f}")
        
    except Exception as e:
        print(f"   ❌ Model creation failed: {e}")
        import traceback
        print(f"   Error details: {traceback.format_exc()[-200:]}")
    
    # Inference demo
    print(f"\n🎯 Sample generation demo...")
    try:
        # Generate a few samples using the diffusion process
        with torch.no_grad():
            samples = model.sample(
                batch_size=3,
                seq_len=16,  # Very short
                num_steps=5   # Very few steps
            )
        
        print(f"   ✅ Generated {samples.shape[0]} samples")
        print(f"   Sample shapes: {samples.shape}")
        print(f"   Sample token ranges: {samples.min().item()}-{samples.max().item()}")
        
        # Show first few tokens of each sample
        for i, sample in enumerate(samples):
            tokens = sample[:8].tolist()  # First 8 tokens
            print(f"   Sample {i+1}: {tokens}")
            
    except Exception as e:
        print(f"   ⚠️ Sample generation had issues: {e}")
        print("   This is expected with an untrained model.")
    
    # CLI Demo
    print(f"\n🖥️  CLI Interface Demo:")
    print(f"   The Hermes CLI provides unified access to all features:")
    print(f"   ")
    print(f"   # Check system info")
    print(f"   python hermes.py utils info")
    print(f"   ")
    print(f"   # Optimize for quality")
    print(f"   python hermes.py optimize quality --strategy bayesian --trials 20")
    print(f"   ")
    print(f"   # Train with optimized config")
    print(f"   python hermes.py train from-config quality_results/optimization_results.json")
    print(f"   ")
    print(f"   # Generate samples")
    print(f"   python hermes.py demo generate --prompt 'def hello():' --length 50")
    print(f"   ")
    print(f"   # See full help")
    print(f"   python hermes.py --help")
    
    print(f"\n✅ Quick start demo completed!")
    print(f"\n🚀 Next Steps:")
    print(f"   1. python hermes.py optimize quality --strategy bayesian --trials 15")
    print(f"   2. python hermes.py train from-config quality_results/optimization_results.json")
    print(f"   3. python hermes.py demo generate --prompt 'import torch' --length 100")


def estimate_params(config):
    """Quick parameter estimation."""
    return (config.vocab_size * config.d_model + 
            config.num_layers * 12 * config.d_model**2 + 
            config.d_model * config.vocab_size)


if __name__ == "__main__":
    quickstart_demo()