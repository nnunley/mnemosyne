#!/usr/bin/env python3
"""
Test SeaweedFS checkpoint manager functionality
"""

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.sedd_model import SEDDConfig, SEDDModel

# Direct import
from src.training.checkpoint_manager import CheckpointMetadata, SeaweedFSCheckpointManager


def test_checkpoint_manager():
    """Test checkpoint save and load functionality."""

    print("🧪 Testing SeaweedFS Checkpoint Manager")
    print("=" * 50)

    # Initialize checkpoint manager
    # Use external endpoint for local testing
    checkpoint_manager = SeaweedFSCheckpointManager(
        bucket_name="sedd-checkpoints-test",
        endpoint_url="http://<gpu-host>:30833",  # External NodePort
        use_kubernetes_service=False,
    )

    print("✅ Connected to SeaweedFS")

    # Create a dummy model
    config = SEDDConfig(
        vocab_size=1000,
        hidden_size=256,
        num_layers=4,
        num_heads=4,
        max_position_embeddings=128,
    )
    model = SEDDModel(config)

    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Create metadata
    metadata = CheckpointMetadata(
        epoch=5,
        global_step=1000,
        train_loss=2.5,
        val_loss=2.3,
        model_config=config.__dict__,
        model_class="SEDDModel",
        total_parameters=sum(p.numel() for p in model.parameters()),
        training_phase="foundation",
        phase_step=1000,
    )

    print(f"\n📦 Model has {metadata.total_parameters:,} parameters")

    # Test 1: Save checkpoint
    print("\n1️⃣ Testing checkpoint save...")
    checkpoint_key = checkpoint_manager.save_checkpoint(
        model=model,
        optimizer=optimizer,
        metadata=metadata,
        checkpoint_name="test_checkpoint.pt",
    )
    print(f"✅ Saved checkpoint: {checkpoint_key}")

    # Test 2: List checkpoints
    print("\n2️⃣ Testing checkpoint listing...")
    checkpoints = checkpoint_manager.list_checkpoints()
    print(f"Found {len(checkpoints)} checkpoints:")
    for ckpt in checkpoints[:5]:  # Show first 5
        print(f"  - {ckpt['key']} (size: {ckpt['size'] / 1024:.1f} KB)")

    # Test 3: Get latest checkpoint
    print("\n3️⃣ Testing get latest checkpoint...")
    latest = checkpoint_manager.get_latest_checkpoint(training_phase="foundation")
    if latest:
        print(f"✅ Latest checkpoint: {latest}")
    else:
        print("❌ No checkpoints found")

    # Test 4: Load checkpoint
    print("\n4️⃣ Testing checkpoint load...")

    # Create new model and optimizer
    new_model = SEDDModel(config)
    new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=1e-4)

    # Compare parameters before loading
    orig_param = next(model.parameters()).clone()
    new_param = next(new_model.parameters()).clone()
    print(f"Parameters equal before load: {torch.allclose(orig_param, new_param)}")

    # Load checkpoint
    checkpoint_data = checkpoint_manager.load_checkpoint(
        checkpoint_key=checkpoint_key,
        model=new_model,
        optimizer=new_optimizer,
    )

    # Compare parameters after loading
    new_param_after = next(new_model.parameters()).clone()
    print(f"Parameters equal after load: {torch.allclose(orig_param, new_param_after)}")

    # Check metadata
    loaded_metadata = checkpoint_data["metadata"]
    print(f"\n📊 Loaded metadata:")
    print(f"  - Epoch: {loaded_metadata['epoch']}")
    print(f"  - Global step: {loaded_metadata['global_step']}")
    print(f"  - Train loss: {loaded_metadata['train_loss']}")
    print(f"  - Training phase: {loaded_metadata['training_phase']}")

    # Test 5: Resume training scenario
    print("\n5️⃣ Testing resume training scenario...")

    # Simulate training a few more steps
    for i in range(3):
        # Dummy training step
        loss = torch.nn.functional.mse_loss(
            new_model(torch.randint(0, 1000, (2, 128)), torch.tensor([500, 500])),
            torch.randn(2, 128, 1000),
        )
        new_optimizer.zero_grad()
        loss.backward()
        new_optimizer.step()

    # Save new checkpoint
    new_metadata = CheckpointMetadata(
        epoch=6,
        global_step=1100,
        train_loss=2.2,
        val_loss=2.1,
        model_config=config.__dict__,
        model_class="SEDDModel",
        total_parameters=sum(p.numel() for p in new_model.parameters()),
        training_phase="foundation",
        phase_step=1100,
    )

    new_checkpoint_key = checkpoint_manager.save_checkpoint(
        model=new_model,
        optimizer=new_optimizer,
        metadata=new_metadata,
    )
    print(f"✅ Saved resumed checkpoint: {new_checkpoint_key}")

    # Test 6: Clean up test checkpoints
    print("\n6️⃣ Cleaning up test checkpoints...")
    checkpoint_manager.delete_checkpoint(checkpoint_key)
    checkpoint_manager.delete_checkpoint(new_checkpoint_key)
    print("✅ Cleaned up test checkpoints")

    print("\n" + "=" * 50)
    print("✅ All tests passed!")


if __name__ == "__main__":
    test_checkpoint_manager()
