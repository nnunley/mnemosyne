#!/usr/bin/env python3
"""
Quick test to verify SEDD + Exercism integration
"""

import torch
from transformers import GPT2TokenizerFast

from src.data.exercism_dataset import ExercismDataset
from src.models.diffusion import NoiseSchedule
from src.models.sedd_losses import ConcreteScoreNetwork, ScoreEntropyLoss


def test_integration():
    print("🧪 Testing SEDD + Exercism Integration...")

    # Check if dataset exists
    data_path = "data/datasets/exercism_training_data.json"
    if not torch.cuda.is_available():
        print("⚠️  CUDA not available, using CPU")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize tokenizer
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    vocab_size = len(tokenizer)

    print(f"📚 Vocabulary size: {vocab_size}")

    # Test dataset loading
    try:
        dataset = ExercismDataset(
            data_path=data_path,
            tokenizer=tokenizer,
            max_length=128,
            languages=["python", "rust", "go"],  # Test with 3 languages
        )
        print(f"✅ Dataset loaded: {len(dataset)} samples")

        # Test a sample
        sample = dataset[0]
        print(f"✅ Sample shape: {sample['input_ids'].shape}")
        print(f"   Language: {sample['language']}")
        print(f"   Exercise: {sample['exercise']}")

    except Exception as e:
        print(f"❌ Dataset loading failed: {e}")
        return False

    # Test SEDD components
    try:
        # Noise schedule
        noise_schedule = NoiseSchedule(
            timesteps=20, schedule_type="uniform", vocab_size=vocab_size  # Small for testing
        ).to(device)
        print("✅ Noise schedule created")

        # Score network (smaller for testing)
        score_network = ConcreteScoreNetwork(
            vocab_size=vocab_size, hidden_size=256, num_layers=2, num_heads=4
        ).to(device)
        print("✅ Score network created")

        # SEDD loss
        sedd_loss = ScoreEntropyLoss(vocab_size=vocab_size).to(device)
        print("✅ SEDD loss created")

    except Exception as e:
        print(f"❌ SEDD components failed: {e}")
        return False

    # Test forward pass
    try:
        # Get batch
        input_ids = sample["input_ids"].unsqueeze(0).to(device)  # Add batch dim
        batch_size = input_ids.size(0)
        timesteps = torch.randint(0, 20, (batch_size,), device=device)

        print(f"✅ Input shape: {input_ids.shape}")
        print(f"   Timesteps: {timesteps}")

        # Forward diffusion
        noisy_tokens, noise_level = noise_schedule.forward_diffusion(input_ids, timesteps)
        print(f"✅ Forward diffusion: {noisy_tokens.shape}")

        # Score prediction
        score_ratios = score_network(noisy_tokens, timesteps)
        print(f"✅ Score prediction: {score_ratios.shape}")

        # Loss computation
        loss = sedd_loss(score_ratios, input_ids, noisy_tokens, timesteps)
        print(f"✅ Loss computation: {loss.item():.4f}")

        # Backward pass
        loss.backward()
        print("✅ Backward pass completed")

    except Exception as e:
        print(f"❌ Forward/backward pass failed: {e}")
        import traceback

        traceback.print_exc()
        return False

    print("\n🎉 All tests passed! SEDD + Exercism integration is working.")
    return True


if __name__ == "__main__":
    success = test_integration()
    if success:
        print("\n🚀 Ready for full training!")
    else:
        print("\n🔧 Fix issues before running full training.")
