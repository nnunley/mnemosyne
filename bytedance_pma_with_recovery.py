#!/usr/bin/env python3
"""
ByteDance PMA with Automatic Recovery
Enhanced production training with OOM recovery mechanisms
"""

import logging
import os
import sys
import time
from pathlib import Path

import torch
import torch.multiprocessing as mp


class RecoveryConfig:
    """Recovery configuration for ByteDance PMA"""

    recovery_config = {
        "enable_auto_recovery": True,
        "max_recovery_attempts": 3,
        "batch_size_reduction_factor": 0.5,  # Reduce batch size by 50% on OOM
        "memory_threshold": 0.9,  # Trigger recovery at 90% memory usage
        "recovery_strategies": [
            "reduce_batch_size",
            "disable_mixed_precision",
            "increase_gradient_accumulation",
            "reduce_sequence_length",
        ],
    }


def monitor_gpu_memory(gpu_id: int) -> float:
    """Monitor GPU memory usage"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(gpu_id)
        reserved = torch.cuda.memory_reserved(gpu_id)
        total = torch.cuda.get_device_properties(gpu_id).total_memory
        usage_ratio = allocated / total
        return usage_ratio
    return 0.0


def recover_from_oom(gpu_id: int, config, attempt: int, logger):
    """Recover from CUDA OOM error"""
    logger.warning(f"🚨 GPU {gpu_id} OOM detected. Recovery attempt {attempt}")

    # Clear GPU memory
    torch.cuda.empty_cache()

    # Strategy 1: Reduce batch size
    if attempt == 1:
        new_batch_size = int(config.training_config["batch_size"] * 0.5)
        config.training_config["batch_size"] = max(1, new_batch_size)
        logger.info(f"📉 Reduced batch size to {config.training_config['batch_size']}")

    # Strategy 2: Disable mixed precision
    elif attempt == 2:
        config.training_config["mixed_precision"] = False
        logger.info("🔧 Disabled mixed precision")

    # Strategy 3: Increase gradient accumulation
    elif attempt == 3:
        config.training_config["gradient_accumulation_steps"] *= 2
        logger.info(
            f"📈 Increased gradient accumulation to {config.training_config['gradient_accumulation_steps']}"
        )

    return config


def train_single_gpu_with_recovery(
    gpu_id: int,
    config,
    barrier: mp.Barrier,
    merge_ready_queue: mp.Queue,
    merge_complete_event: mp.Event,
    shutdown_event: mp.Event,
):
    """Train with automatic recovery mechanisms"""

    logger = logging.getLogger(f"GPU{gpu_id}")
    recovery_attempts = 0
    max_attempts = config.recovery_config["max_recovery_attempts"]

    while recovery_attempts <= max_attempts:
        try:
            # Setup training (similar to original)
            device = torch.device(f"cuda:{gpu_id}")
            torch.cuda.set_device(gpu_id)

            # Create model with current config
            # ... (model creation code)

            # Training loop with memory monitoring
            while global_step < config.training_config["max_steps"]:
                # Monitor memory before each step
                memory_usage = monitor_gpu_memory(gpu_id)
                if memory_usage > config.recovery_config["memory_threshold"]:
                    logger.warning(f"⚠️  GPU {gpu_id} memory usage: {memory_usage:.2f}")

                # Training step
                # ... (training code)

        except torch.cuda.OutOfMemoryError as e:
            logger.error(f"💥 GPU {gpu_id} OOM: {str(e)}")

            if recovery_attempts < max_attempts:
                recovery_attempts += 1
                config = recover_from_oom(gpu_id, config, recovery_attempts, logger)

                # Wait a bit for memory to clear
                time.sleep(5)
                torch.cuda.empty_cache()

                logger.info(f"🔄 Restarting GPU {gpu_id} training with recovery config")
                continue
            else:
                logger.error(f"❌ GPU {gpu_id} failed after {max_attempts} recovery attempts")
                return

        except Exception as e:
            logger.error(f"💥 GPU {gpu_id} unexpected error: {str(e)}")
            return

        # If we reach here, training completed successfully
        break


def graceful_degradation_coordinator(config, failed_gpus: set, active_gpus: set):
    """Coordinate training with failed GPUs"""

    logger = logging.getLogger("Recovery-Coordinator")

    if len(failed_gpus) > 0:
        logger.warning(f"⚠️  GPUs {failed_gpus} have failed. Continuing with {active_gpus}")

        # Adjust merge frequency for remaining GPUs
        if len(active_gpus) == 1:
            logger.info("🔄 Single GPU mode: Disabling merging, continuing with checkpoints")

        # Could implement other adjustments here
        # - Reduce merge frequency
        # - Adjust learning rate
        # - Save more frequent checkpoints


# Example of enhanced merge strategy with fault tolerance
def fault_tolerant_merge(config, step, available_gpus, logger):
    """Merge checkpoints with fault tolerance"""

    logger.info(f"🔀 Attempting merge at step {step} with GPUs: {available_gpus}")

    checkpoints = []
    for gpu_id in available_gpus:
        checkpoint_path = (
            Path(config.pma_config["checkpoint_dir"]) / f"gpu{gpu_id}" / f"checkpoint_step{step}.pt"
        )
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            checkpoints.append(checkpoint)
            logger.info(f"✅ Loaded checkpoint from GPU {gpu_id}")
        else:
            logger.warning(f"⚠️  Missing checkpoint from GPU {gpu_id}")

    if len(checkpoints) == 0:
        logger.error("❌ No checkpoints available for merge")
        return None

    if len(checkpoints) == 1:
        logger.info("ℹ️  Single checkpoint - using as-is (no averaging needed)")
        merged_checkpoint = checkpoints[0]
    else:
        # Perform merge with available checkpoints
        logger.info(f"🔀 Merging {len(checkpoints)} checkpoints")
        # ... (merging logic)

    return merged_checkpoint


if __name__ == "__main__":
    print("🛡️  ByteDance PMA with Automatic Recovery")
    print("Features:")
    print("- Automatic OOM recovery")
    print("- Progressive parameter adjustment")
    print("- Graceful degradation")
    print("- Fault-tolerant merging")
