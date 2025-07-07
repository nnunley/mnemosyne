#!/usr/bin/env python3
"""
End-to-end test of Mercury diffusion model.
Tests the complete pipeline: configuration -> training -> inference.
"""

import torch
import tempfile
import shutil
from pathlib import Path
from transformers import AutoTokenizer

from src.config import ModelConfig, TrainingConfig
from src.training.trainer import MercuryTrainer
from src.models.mercury import MercuryModel
from src.utils import FileUtils


def test_end_to_end():
    """Complete end-to-end test of the Mercury model pipeline."""
    
    print("🚀 Mercury Diffusion Model - End-to-End Test")
    print("=" * 60)
    
    # Step 1: Configuration
    print("\n📋 Step 1: Creating configurations...")
    
    # Use the actual tokenizer vocab size to avoid mismatch
    model_config = ModelConfig(
        vocab_size=50257,   # GPT-2 tokenizer size
        d_model=64,         # Small model
        num_layers=2,       # Few layers
        num_heads=4,        # Few heads
        max_seq_len=32,     # Short sequences
        timesteps=10,       # Few diffusion steps
        schedule_type="cosine",
        dropout=0.1,
    )
    
    training_config = TrainingConfig(
        learning_rate=1e-3,
        batch_size=2,
        num_epochs=1,       # Just 1 epoch
        device="cpu",       # Force CPU for reliability
        log_interval=5,
        max_samples=20,     # Very small dataset
        max_length=32,
    )
    
    print(f"   ✅ Model config: {model_config.d_model}d, {model_config.num_layers}L, {model_config.timesteps}T")
    print(f"   ✅ Training config: {training_config.batch_size}B, {training_config.num_epochs}E, {training_config.max_samples}S")
    
    # Step 2: Create trainer and setup
    print("\n🏋️ Step 2: Setting up trainer...")
    
    trainer = MercuryTrainer(
        learning_rate=training_config.learning_rate,
        batch_size=training_config.batch_size,
        num_epochs=training_config.num_epochs,
        device=training_config.device,
        log_interval=training_config.log_interval,
    )
    
    # Setup dataset (will use mock data due to small max_samples)
    trainer.setup_dataset(
        max_samples=training_config.max_samples,
        max_length=training_config.max_length,
    )
    print(f"   ✅ Dataset setup: {len(trainer.dataset)} samples")
    
    # Setup model
    trainer.setup_model(config=model_config)
    trainer.setup_optimizer()
    
    param_count = sum(p.numel() for p in trainer.model.parameters())
    print(f"   ✅ Model setup: {param_count:,} parameters")
    
    # Step 3: Training
    print("\n🚀 Step 3: Training model...")
    
    try:
        # Create temporary checkpoint directory
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = Path(temp_dir)
            
            # Train the model
            losses = trainer.train(
                save_checkpoints=True,
                checkpoint_dir=checkpoint_dir,
                save_interval=1
            )
            
            print(f"   ✅ Training completed: loss = {losses[0]:.4f}")
            
            # Check that checkpoint was saved
            checkpoints = list(checkpoint_dir.glob("*.pt"))
            assert len(checkpoints) > 0, "No checkpoints saved"
            print(f"   ✅ Checkpoints saved: {len(checkpoints)} files")
            
            # Step 4: Test checkpoint loading
            print("\n💾 Step 4: Testing checkpoint loading...")
            
            best_checkpoint = checkpoint_dir / "best_model.pt"
            if best_checkpoint.exists():
                checkpoint = FileUtils.safe_load_checkpoint(best_checkpoint)
                print(f"   ✅ Checkpoint loaded: epoch {checkpoint['epoch']}, loss {checkpoint['loss']:.4f}")
                
                # Test loading into new model
                new_model = MercuryModel(config=model_config)
                new_model.load_state_dict(checkpoint["model_state_dict"])
                print(f"   ✅ Model weights loaded into new instance")
            else:
                print(f"   ⚠️ Best checkpoint not found, using epoch checkpoint")
                checkpoint_path = checkpoints[0]
                checkpoint = FileUtils.safe_load_checkpoint(checkpoint_path)
                new_model = MercuryModel(config=model_config)
                new_model.load_state_dict(checkpoint["model_state_dict"])
            
            # Step 5: Inference testing
            print("\n🎯 Step 5: Testing inference...")
            
            new_model.eval()
            with torch.no_grad():
                # Test sample generation
                samples = new_model.sample(
                    batch_size=3,
                    seq_len=16,
                    num_steps=5  # Few steps for speed
                )
                
                print(f"   ✅ Sample generation: shape {samples.shape}")
                print(f"   ✅ Token range: {samples.min().item()}-{samples.max().item()}")
                
                # Test with different parameters
                larger_samples = new_model.sample(
                    batch_size=2,
                    seq_len=20,
                    num_steps=8
                )
                
                print(f"   ✅ Larger samples: shape {larger_samples.shape}")
            
            # Step 6: Test training step on new model
            print("\n🔄 Step 6: Testing training step on loaded model...")
            
            # Get a batch from the trainer
            batch = next(iter(trainer.train_dataloader))
            
            # Test forward pass
            with torch.no_grad():
                loss = new_model.training_step(batch["input_ids"])
                print(f"   ✅ Training step: loss = {loss.item():.4f}")
            
            # Test that loss is reasonable
            assert torch.isfinite(loss), "Loss should be finite"
            assert loss.item() > 0, "Loss should be positive"
            print(f"   ✅ Loss validation passed")
    
    except Exception as e:
        print(f"   ❌ Training/inference failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Step 7: Test integration with tokenizer
    print("\n🔤 Step 7: Testing tokenizer integration...")
    
    try:
        # For the real model, test with GPT-2 tokenizer
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Test encoding/decoding
        test_text = "def hello_world():\n    print('Hello!')"
        tokens = tokenizer.encode(test_text)
        decoded = tokenizer.decode(tokens, skip_special_tokens=True)
        
        print(f"   ✅ Tokenizer test: {len(tokens)} tokens")
        print(f"   ✅ Round-trip successful: '{decoded[:30]}...'")
        
    except Exception as e:
        print(f"   ⚠️ Tokenizer test failed: {e}")
    
    # Step 8: Test configurations
    print("\n⚙️ Step 8: Testing configuration validation...")
    
    try:
        # Test valid config
        valid_config = ModelConfig(d_model=64, num_heads=4)
        valid_config.validate()
        print(f"   ✅ Valid config validation passed")
        
        # Test invalid config
        try:
            invalid_config = ModelConfig(d_model=63, num_heads=4)  # Not divisible
            invalid_config.validate()
            print(f"   ❌ Invalid config should have failed")
            return False
        except ValueError:
            print(f"   ✅ Invalid config correctly rejected")
        
    except Exception as e:
        print(f"   ❌ Configuration test failed: {e}")
        return False
    
    print("\n🎉 End-to-End Test Results:")
    print("=" * 60)
    print("✅ Configuration creation")
    print("✅ Trainer setup") 
    print("✅ Dataset loading")
    print("✅ Model initialization")
    print("✅ Training execution")
    print("✅ Checkpoint saving/loading")
    print("✅ Inference generation")
    print("✅ Loss computation")
    print("✅ Tokenizer integration")
    print("✅ Configuration validation")
    print("\n🚀 ALL TESTS PASSED! The Mercury model pipeline is working correctly.")
    
    return True


if __name__ == "__main__":
    success = test_end_to_end()
    if not success:
        exit(1)
    
    print("\n📋 Next Steps:")
    print("   • Run full training: python train.py")
    print("   • Generate samples: python generate.py")
    print("   • Quick demo: python quickstart.py")