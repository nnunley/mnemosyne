#!/usr/bin/env python3
"""
Mercury Diffusion Model - Quick Start Demo
Minimal example showing training and inference in one script.
"""

import torch
from src.config import ModelConfig
from src.training.trainer import MercuryTrainer
from transformers import AutoTokenizer


def quickstart_demo():
    """Quick demonstration of Mercury model training and inference."""
    
    print("🪐 Mercury Diffusion Model - Quick Start Demo")
    print("=" * 60)
    print("This demo shows minimal training and inference.")
    print("For full training, use train.py and generate.py")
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
    
    # Create trainer with very small dataset
    print(f"\n🏋️ Creating trainer...")
    trainer = MercuryTrainer(
        learning_rate=1e-3,
        batch_size=2,
        num_epochs=1,  # Just 1 epoch
        device="cpu",  # Force CPU for compatibility
        log_interval=5,
    )
    
    # Setup with tiny dataset (uses mock data)
    print(f"📥 Setting up dataset (using mock data)...")
    trainer.setup_dataset(max_samples=20, max_length=32)  # Tiny dataset
    
    # Setup model
    print(f"🧠 Setting up model...")
    trainer.setup_model(config=config)
    trainer.setup_optimizer()
    
    actual_params = sum(p.numel() for p in trainer.model.parameters())
    print(f"   ✅ Model created: {actual_params:,} parameters")
    
    # Quick training
    print(f"\n🚀 Training (this will be quick)...")
    try:
        losses = trainer.train()
        print(f"   ✅ Training completed! Final loss: {losses[0]:.4f}")
    except Exception as e:
        print(f"   ⚠️ Training had issues: {e}")
        print("   Continuing with inference demo...")
    
    # Inference demo
    print(f"\n🎯 Inference demo...")
    try:
        # Generate a few samples
        samples = trainer.model.sample(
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
        print(f"   ❌ Inference failed: {e}")
    
    print(f"\n✅ Quick start demo completed!")
    print(f"\nFor full training and better results:")
    print(f"   python train.py      # Train a real model")
    print(f"   python generate.py   # Generate code samples")


def estimate_params(config):
    """Quick parameter estimation."""
    return (config.vocab_size * config.d_model + 
            config.num_layers * 12 * config.d_model**2 + 
            config.d_model * config.vocab_size)


if __name__ == "__main__":
    quickstart_demo()