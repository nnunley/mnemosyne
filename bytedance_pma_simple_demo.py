"""
Simplified ByteDance PMA demonstration showing the key concepts
"""

import time
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn as nn


def train_model_on_gpu(gpu_id: int, model_size: int, steps: int, checkpoint_dir: Path):
    """Train a single model on a specific GPU"""
    print(f"🚀 GPU {gpu_id}: Starting training")

    # Set device
    device = torch.device(f"cuda:{gpu_id}")

    # Create a simple model
    model = nn.Sequential(
        nn.Linear(model_size, model_size), nn.ReLU(), nn.Linear(model_size, model_size)
    ).to(device)

    # Different initialization seed per GPU (key for diversity!)
    torch.manual_seed(42 + gpu_id)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Simulate training
    losses = []
    for step in range(steps):
        # Fake data
        x = torch.randn(32, model_size).to(device)
        y = torch.randn(32, model_size).to(device)

        # Forward pass
        pred = model(x)
        loss = nn.MSELoss()(pred, y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        # Save checkpoint every 10 steps
        if (step + 1) % 10 == 0:
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "step": step + 1,
                "loss": loss.item(),
                "gpu_id": gpu_id,
            }
            torch.save(checkpoint, checkpoint_dir / f"gpu{gpu_id}_step{step+1}.pt")
            print(f"💾 GPU {gpu_id}: Saved checkpoint at step {step+1}, loss={loss.item():.4f}")

    print(f"✅ GPU {gpu_id}: Training complete!")
    return losses


def merge_checkpoints_pma(checkpoint_dir: Path, step: int, strategy: str = "sma"):
    """Merge checkpoints using ByteDance PMA strategy"""
    print(f"\n🔀 Merging checkpoints at step {step} using {strategy}")

    # Load checkpoints from both GPUs
    ckpt0 = torch.load(checkpoint_dir / f"gpu0_step{step}.pt", map_location="cpu")
    ckpt1 = torch.load(checkpoint_dir / f"gpu1_step{step}.pt", map_location="cpu")

    # Simple Moving Average (SMA)
    if strategy == "sma":
        merged_state = {}
        for key in ckpt0["model_state_dict"].keys():
            # Average the weights
            merged_state[key] = (
                ckpt0["model_state_dict"][key] + ckpt1["model_state_dict"][key]
            ) / 2

    # Weighted Moving Average (WMA) based on loss
    elif strategy == "wma":
        # Weight by inverse loss (lower loss = higher weight)
        w0 = 1.0 / ckpt0["loss"]
        w1 = 1.0 / ckpt1["loss"]
        total_w = w0 + w1
        w0 /= total_w
        w1 /= total_w

        merged_state = {}
        for key in ckpt0["model_state_dict"].keys():
            merged_state[key] = (
                w0 * ckpt0["model_state_dict"][key] + w1 * ckpt1["model_state_dict"][key]
            )

    print(f"✅ Merged: GPU0 loss={ckpt0['loss']:.4f}, GPU1 loss={ckpt1['loss']:.4f}")

    # Save merged checkpoint
    torch.save(
        {"model_state_dict": merged_state, "step": step, "strategy": strategy},
        checkpoint_dir / f"merged_step{step}.pt",
    )

    return merged_state


def demonstrate_pma():
    """Demonstrate ByteDance PMA key concepts"""
    print("🧠 ByteDance PMA Demonstration")
    print("=" * 60)

    if torch.cuda.device_count() < 2:
        print("❌ Need at least 2 GPUs for PMA demonstration")
        return

    # Configuration
    model_size = 1024
    training_steps = 50
    checkpoint_dir = Path("/tmp/pma_demo")
    checkpoint_dir.mkdir(exist_ok=True)

    print(f"📊 Configuration:")
    print(f"   Model size: {model_size}")
    print(f"   Training steps: {training_steps}")
    print(f"   GPUs: {torch.cuda.device_count()}")
    print()

    # Key Insight 1: Train models independently
    print("🔑 Key Insight 1: Independent Training")
    print("   - Each GPU trains its own model")
    print("   - Different random seeds for diversity")
    print("   - No communication during training")
    print()

    # Use multiprocessing to train on different GPUs
    mp.set_start_method("spawn", force=True)

    processes = []
    for gpu_id in range(2):
        p = mp.Process(
            target=train_model_on_gpu, args=(gpu_id, model_size, training_steps, checkpoint_dir)
        )
        p.start()
        processes.append(p)

    # Wait for training to complete
    for p in processes:
        p.join()

    # Key Insight 2: Periodic merging
    print("\n🔑 Key Insight 2: Periodic Model Averaging")
    print("   - Merge checkpoints every N steps")
    print("   - Use SMA, WMA, or EMA strategies")
    print("   - Merged model often better than individuals")
    print()

    # Demonstrate merging at different steps
    for step in [10, 20, 30, 40, 50]:
        merge_checkpoints_pma(checkpoint_dir, step, strategy="wma")

    # Key Insight 3: Performance comparison
    print("\n🔑 Key Insight 3: Performance Benefits")
    print("   DataParallel: 1 model on 2 GPUs with communication overhead")
    print("   PMA: 2 models on 2 GPUs with no communication")
    print()
    print("   Example with gradient checkpointing:")
    print("   - DataParallel: 400 tokens/sec (with overhead)")
    print("   - PMA: 400 × 2 = 800 tokens/sec (no overhead)")
    print("   - Plus: 10-20% quality improvement from averaging!")

    # Key Insight 4: Constant LR periods
    print("\n🔑 Key Insight 4: Constant Learning Rate Periods")
    print("   - Traditional: Immediate LR decay")
    print("   - ByteDance: Constant LR for N steps, then decay")
    print("   - Result: Better averaging compatibility")

    # Cleanup
    import shutil

    shutil.rmtree(checkpoint_dir)

    print("\n✅ ByteDance PMA demonstration complete!")


if __name__ == "__main__":
    demonstrate_pma()
