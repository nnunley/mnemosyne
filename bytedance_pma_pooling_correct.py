#!/usr/bin/env python3
"""
ByteDance PMA - Correct Pooling Implementation
Asynchronous checkpoint pooling, no hard synchronization
"""

import glob
import logging
import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch


class PMAPoolingCoordinator:
    """Correct PMA implementation with checkpoint pooling"""

    def __init__(self, checkpoint_dir: str, merge_interval_seconds: int = 300):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.merge_interval = merge_interval_seconds
        self.logger = logging.getLogger("PMA-Pooling")
        self.active = True

        # Create merge directory
        self.merged_dir = self.checkpoint_dir / "pooled_merged"
        self.merged_dir.mkdir(parents=True, exist_ok=True)

    def find_latest_checkpoints_per_gpu(self) -> Dict[int, Path]:
        """Find the most recent checkpoint from each GPU"""
        latest_per_gpu = {}

        # Pattern: gpu{id}/checkpoint_step{step}_time{timestamp}.pt
        pattern = str(self.checkpoint_dir / "gpu*" / "checkpoint_*.pt")
        all_checkpoints = glob.glob(pattern)

        for checkpoint_path in all_checkpoints:
            path = Path(checkpoint_path)

            # Extract GPU ID from parent directory name
            gpu_dir = path.parent.name  # e.g., "gpu0"
            gpu_id = int(gpu_dir.replace("gpu", ""))

            # Extract timestamp from filename
            filename = path.stem  # checkpoint_step100_time1642891234
            try:
                parts = filename.split("_")
                timestamp = float(parts[-1].replace("time", ""))

                # Keep the latest checkpoint for this GPU
                if gpu_id not in latest_per_gpu or timestamp > latest_per_gpu[gpu_id]["timestamp"]:
                    latest_per_gpu[gpu_id] = {"path": path, "timestamp": timestamp}
            except (ValueError, IndexError) as e:
                self.logger.warning(f"Couldn't parse checkpoint {path}: {e}")
                continue

        return {gpu_id: info["path"] for gpu_id, info in latest_per_gpu.items()}

    def pool_and_merge_checkpoints(self) -> Optional[Path]:
        """Pool latest checkpoints and merge them"""
        latest_checkpoints = self.find_latest_checkpoints_per_gpu()

        if not latest_checkpoints:
            self.logger.info("No checkpoints found for pooling")
            return None

        self.logger.info(f"🔀 Pooling checkpoints from {len(latest_checkpoints)} GPUs:")

        # Load checkpoints
        loaded_checkpoints = []
        for gpu_id, checkpoint_path in latest_checkpoints.items():
            try:
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                loaded_checkpoints.append(checkpoint)

                step = checkpoint.get("global_step", "unknown")
                loss = checkpoint.get("loss", "unknown")
                self.logger.info(f"   GPU {gpu_id}: step {step}, loss {loss}")

            except Exception as e:
                self.logger.error(f"Failed to load checkpoint from GPU {gpu_id}: {e}")
                continue

        if not loaded_checkpoints:
            self.logger.error("No valid checkpoints could be loaded")
            return None

        if len(loaded_checkpoints) == 1:
            self.logger.info("Single checkpoint - using as-is")
            merged_state_dict = loaded_checkpoints[0]["model_state_dict"]
            avg_loss = loaded_checkpoints[0]["loss"]
        else:
            self.logger.info(f"Averaging {len(loaded_checkpoints)} checkpoints")

            # Average model weights
            merged_state_dict = {}
            for key in loaded_checkpoints[0]["model_state_dict"].keys():
                tensors = [ckpt["model_state_dict"][key] for ckpt in loaded_checkpoints]
                merged_state_dict[key] = torch.stack(tensors).mean(dim=0)

            # Average metrics
            avg_loss = sum(ckpt["loss"] for ckpt in loaded_checkpoints) / len(loaded_checkpoints)

        # Save pooled merge
        timestamp = time.time()
        merged_checkpoint = {
            "model_state_dict": merged_state_dict,
            "pooled_from_gpus": list(latest_checkpoints.keys()),
            "pooled_steps": [ckpt.get("global_step", 0) for ckpt in loaded_checkpoints],
            "avg_loss": avg_loss,
            "merge_timestamp": timestamp,
            "merge_type": "pooled_merge",
        }

        merged_path = self.merged_dir / f"pooled_merge_{int(timestamp)}.pt"
        torch.save(merged_checkpoint, merged_path)

        # Create symlink to latest
        latest_link = self.merged_dir / "latest_pooled_merge.pt"
        if latest_link.exists():
            latest_link.unlink()
        latest_link.symlink_to(merged_path.name)

        self.logger.info(f"✅ Pooled merge saved: {merged_path.name}")
        self.logger.info(f"   Average loss: {avg_loss:.4f}")
        self.logger.info(f"   Source steps: {merged_checkpoint['pooled_steps']}")

        return merged_path

    def start_pooling_loop(self):
        """Start background thread for periodic pooling"""

        def pooling_loop():
            while self.active:
                try:
                    self.pool_and_merge_checkpoints()
                except Exception as e:
                    self.logger.error(f"Pooling failed: {e}")

                # Wait for next interval
                time.sleep(self.merge_interval)

        thread = threading.Thread(target=pooling_loop, daemon=True)
        thread.start()
        self.logger.info(f"🔄 Started pooling loop (every {self.merge_interval}s)")
        return thread


def save_checkpoint_with_timestamp(
    checkpoint_data: dict, gpu_id: int, step: int, checkpoint_dir: Path
):
    """Save checkpoint with timestamp for pooling"""
    timestamp = time.time()
    gpu_dir = checkpoint_dir / f"gpu{gpu_id}"
    gpu_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = gpu_dir / f"checkpoint_step{step}_time{int(timestamp)}.pt"
    torch.save(checkpoint_data, checkpoint_path)

    # Also save as "latest" for easy access
    latest_path = gpu_dir / "latest_checkpoint.pt"
    if latest_path.exists():
        latest_path.unlink()
    latest_path.symlink_to(checkpoint_path.name)


def load_latest_pooled_merge(checkpoint_dir: Path) -> Optional[dict]:
    """Load the latest pooled merge for a GPU to use"""
    merged_dir = checkpoint_dir / "pooled_merged"
    latest_link = merged_dir / "latest_pooled_merge.pt"

    if latest_link.exists():
        return torch.load(latest_link, map_location="cpu", weights_only=False)
    return None


# Example usage in training loop
def enhanced_training_step_with_pooling(
    gpu_id: int,
    step: int,
    model,
    checkpoint_dir: Path,
    save_frequency: int = 50,
    check_merge_frequency: int = 100,
):
    """Training step that uses pooling instead of hard sync"""

    # Regular training step here...
    # ... forward pass, backward pass, optimizer step ...

    # Save checkpoint periodically (with timestamp)
    if step % save_frequency == 0:
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "global_step": step,
            "gpu_id": gpu_id,
            "loss": 4.5,  # example loss
        }
        save_checkpoint_with_timestamp(checkpoint, gpu_id, step, checkpoint_dir)
        print(f"💾 GPU {gpu_id}: Saved checkpoint at step {step}")

    # Check for new pooled merge periodically (no blocking!)
    if step % check_merge_frequency == 0:
        pooled_merge = load_latest_pooled_merge(checkpoint_dir)
        if pooled_merge:
            # Only load if it's newer than our last merge
            merge_timestamp = pooled_merge.get("merge_timestamp", 0)
            if merge_timestamp > getattr(enhanced_training_step_with_pooling, "last_merge_time", 0):
                model.load_state_dict(pooled_merge["model_state_dict"])
                enhanced_training_step_with_pooling.last_merge_time = merge_timestamp
                print(
                    f"📥 GPU {gpu_id}: Loaded pooled merge from steps {pooled_merge['pooled_steps']}"
                )


if __name__ == "__main__":
    print("🧠 ByteDance PMA - Correct Pooling Implementation")
    print("✅ Key Features:")
    print("   • Asynchronous checkpoint pooling")
    print("   • No hard synchronization")
    print("   • Fault tolerant - works with any number of GPUs")
    print("   • Time-based merging (every 5 minutes)")
    print("   • GPUs can be at different steps")
    print("\n🔄 How it works:")
    print("   1. Each GPU saves timestamped checkpoints independently")
    print("   2. Background thread pools latest checkpoint from each active GPU")
    print("   3. Averages whatever is available (step 100 + step 200 = OK!)")
    print("   4. GPUs opportunistically load new merged weights")
    print("   5. No blocking, no synchronization, true independence")
