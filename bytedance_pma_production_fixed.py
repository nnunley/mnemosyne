#!/usr/bin/env python3
"""
ByteDance PMA Production Training - Fixed for PyTorch 2.6+
Full implementation with torch.load weights_only fix
"""

import json
import logging
import multiprocessing as mp
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from tqdm import tqdm
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler("/tmp/pma_training.log")],
)


class PMAConfig:
    """Production configuration for ByteDance PMA training"""

    # Model architecture
    model_config = {
        "vocab_size": 50257,
        "n_positions": 1024,
        "n_ctx": 1024,
        "n_embd": 1024,
        "n_layer": 16,
        "n_head": 16,
        "activation_function": "gelu_new",
        "resid_pdrop": 0.1,
        "embd_pdrop": 0.1,
        "attn_pdrop": 0.1,
        "use_cache": False,  # Required for gradient checkpointing
    }

    # Training settings
    training_config = {
        "batch_size": 16,  # Per GPU
        "learning_rate": 5e-4,
        "weight_decay": 0.01,
        "warmup_steps": 100,
        "max_steps": 1000,  # Full training
        "gradient_accumulation_steps": 2,
        "gradient_checkpointing": True,
        "mixed_precision": True,
        "clip_grad_norm": 1.0,
    }

    # PMA specific
    pma_config = {
        "num_gpus": 2,
        "merge_frequency": 100,  # Steps between merges
        "merge_strategy": "ema",  # 'sma', 'wma', or 'ema'
        "ema_decay": 0.999,
        "save_frequency": 200,
        "checkpoint_dir": "/fast/pma_checkpoints",
        "constant_lr_steps": 50,  # ByteDance insight
        "enable_recovery": True,
    }

    # Dataset
    dataset_config = {
        "name": "wikitext",
        "subset": "wikitext-103-raw-v1",
        "max_length": 512,
        "num_samples": 10000,  # Full dataset sampling
    }

    # Tracking
    tracking_config = {
        "experiment_name": "bytedance-pma-production",
        "run_name": f'pma_production_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
        "log_frequency": 50,
    }


def setup_gpu_training(gpu_id: int, config: PMAConfig) -> Tuple[torch.device, logging.Logger]:
    """Setup GPU-specific training environment"""
    # Set CUDA device for this process
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")

    # Create process-specific logger
    logger = logging.getLogger(f"GPU{gpu_id}")
    logger.info(f"🚀 Initializing training on GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}")

    # Set random seed for reproducibility + diversity
    torch.manual_seed(42 + gpu_id * 100)
    np.random.seed(42 + gpu_id * 100)

    return device, logger


def create_model_and_optimizer(
    config: PMAConfig, device: torch.device
) -> Tuple[nn.Module, torch.optim.Optimizer, object]:
    """Create model, optimizer, and scheduler"""
    # Create model
    model_config = GPT2Config(**config.model_config)
    model = GPT2LMHeadModel(model_config).to(device)

    # Enable gradient checkpointing if requested
    if config.training_config["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()

    # Count parameters
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Model created with {params/1e6:.1f}M parameters")

    # Create optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config.training_config["learning_rate"],
        weight_decay=config.training_config["weight_decay"],
        betas=(0.9, 0.95),  # GPT-3 settings
        eps=1e-8,
    )

    # Create scheduler with ByteDance constant LR periods
    def lr_lambda(step):
        # Constant LR for first N steps
        if step < config.pma_config["constant_lr_steps"]:
            return 1.0
        # Then cosine decay
        progress = (step - config.pma_config["constant_lr_steps"]) / (
            config.training_config["max_steps"] - config.pma_config["constant_lr_steps"]
        )
        return max(0.1, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    return model, optimizer, scheduler


def load_and_prepare_data(
    config: PMAConfig, tokenizer, device: torch.device, logger: logging.Logger
) -> List[torch.Tensor]:
    """Load dataset and prepare batches"""
    logger.info("📚 Loading dataset...")

    # Load WikiText-103
    dataset = load_dataset(
        config.dataset_config["name"],
        config.dataset_config["subset"],
        split="train",
        streaming=True,
    )

    # Collect texts
    texts = []
    for i, example in enumerate(dataset):
        if len(texts) >= config.dataset_config["num_samples"]:
            break
        if example["text"] and len(example["text"].strip()) > 100:
            texts.append(example["text"])

    logger.info(f"Collected {len(texts)} text samples")

    # Tokenize
    logger.info("🔤 Tokenizing...")
    all_input_ids = []

    for text in tqdm(texts, desc="Tokenizing"):
        encoding = tokenizer(
            text,
            truncation=True,
            max_length=config.dataset_config["max_length"],
            padding=False,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].squeeze()

        if len(input_ids) >= 50:  # Min sequence length
            all_input_ids.append(input_ids)

    # Create batches
    batch_size = config.training_config["batch_size"]
    batches = []

    for i in range(0, len(all_input_ids), batch_size):
        batch_ids = all_input_ids[i : i + batch_size]

        if len(batch_ids) < batch_size:
            # Pad last batch if needed
            while len(batch_ids) < batch_size:
                batch_ids.append(all_input_ids[i % len(all_input_ids)])

        # Pad sequences to same length
        max_len = max(len(seq) for seq in batch_ids)
        padded_batch = []

        for seq in batch_ids:
            if len(seq) < max_len:
                padding = torch.full((max_len - len(seq),), tokenizer.pad_token_id)
                padded = torch.cat([seq, padding])
            else:
                padded = seq[:max_len]
            padded_batch.append(padded)

        batch_tensor = torch.stack(padded_batch).to(device)
        batches.append(batch_tensor)

    logger.info(f"Created {len(batches)} batches")
    return batches


def train_single_gpu(
    gpu_id: int,
    config: PMAConfig,
    barrier: mp.Barrier,
    merge_ready_queue: mp.Queue,
    merge_complete_event: mp.Event,
    shutdown_event: mp.Event,
):
    """Train a single model on one GPU"""

    # Setup
    device, logger = setup_gpu_training(gpu_id, config)

    # Create tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Create model and optimizer
    model, optimizer, scheduler = create_model_and_optimizer(config, device)

    # Load data
    batches = load_and_prepare_data(config, tokenizer, device, logger)

    # Setup mixed precision
    scaler = GradScaler() if config.training_config["mixed_precision"] else None

    # Setup checkpointing
    checkpoint_dir = Path(config.pma_config["checkpoint_dir"]) / f"gpu{gpu_id}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Training state
    global_step = 0
    epoch = 0
    total_loss = 0
    best_loss = float("inf")
    tokens_processed = 0
    start_time = time.time()

    logger.info("🏃 Starting training loop...")
    model.train()

    while global_step < config.training_config["max_steps"] and not shutdown_event.is_set():
        for batch_idx, batch in enumerate(batches):
            if global_step >= config.training_config["max_steps"]:
                break

            # Forward pass
            if config.training_config["mixed_precision"]:
                with autocast():
                    outputs = model(batch, labels=batch)
                    loss = outputs.loss / config.training_config["gradient_accumulation_steps"]
            else:
                outputs = model(batch, labels=batch)
                loss = outputs.loss / config.training_config["gradient_accumulation_steps"]

            # Backward pass
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            # Gradient accumulation
            if (batch_idx + 1) % config.training_config["gradient_accumulation_steps"] == 0:
                # Gradient clipping
                if scaler:
                    scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.training_config["clip_grad_norm"]
                )

                # Optimizer step
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                # Update metrics
                global_step += 1
                total_loss += loss.item() * config.training_config["gradient_accumulation_steps"]
                tokens_processed += batch.numel()

                # Logging
                if global_step % config.tracking_config["log_frequency"] == 0:
                    avg_loss = total_loss / global_step
                    perplexity = np.exp(min(avg_loss, 10))
                    elapsed = (time.time() - start_time) / 60
                    tokens_per_sec = tokens_processed / (time.time() - start_time)
                    current_lr = scheduler.get_last_lr()[0]

                    # GPU memory stats
                    allocated = torch.cuda.memory_allocated(gpu_id) / 1024**3
                    reserved = torch.cuda.memory_reserved(gpu_id) / 1024**3

                    logger.info(
                        f"Step {global_step}/{config.training_config['max_steps']}: "
                        f"Loss {avg_loss:.4f}, PPL {perplexity:.2f}, "
                        f"LR {current_lr:.6f}, Tokens/s {tokens_per_sec:.0f}, "
                        f"GPU {allocated:.1f}/{reserved:.1f}GB, "
                        f"Time {elapsed:.1f}m"
                    )

                # Save checkpoint for merging
                if global_step % config.pma_config["merge_frequency"] == 0:
                    checkpoint = {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "global_step": global_step,
                        "epoch": epoch,
                        "loss": avg_loss,
                        "perplexity": perplexity,
                        "gpu_id": gpu_id,
                        "config": config.__dict__,
                    }

                    checkpoint_path = checkpoint_dir / f"checkpoint_step{global_step}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    logger.info(f"💾 Saved checkpoint at step {global_step}")

                    # Signal ready for merge
                    merge_ready_queue.put((gpu_id, global_step))

                    # Wait for merge completion
                    merge_complete_event.wait()
                    merge_complete_event.clear()

                    # Load merged weights if available
                    merged_path = (
                        Path(config.pma_config["checkpoint_dir"])
                        / "merged"
                        / f"merged_step{global_step}.pt"
                    )
                    if merged_path.exists():
                        logger.info(f"📥 Loading merged weights from step {global_step}")
                        # FIXED: Use weights_only=False for compatibility
                        merged_checkpoint = torch.load(
                            merged_path, map_location=device, weights_only=False
                        )
                        model.load_state_dict(merged_checkpoint["model_state_dict"])

                # Save full checkpoint periodically
                if global_step % config.pma_config["save_frequency"] == 0:
                    full_checkpoint = {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "global_step": global_step,
                        "epoch": epoch,
                        "loss": avg_loss,
                        "perplexity": perplexity,
                        "tokens_processed": tokens_processed,
                        "training_time": time.time() - start_time,
                        "config": config.__dict__,
                    }

                    save_path = checkpoint_dir / f"full_checkpoint_step{global_step}.pt"
                    torch.save(full_checkpoint, save_path)
                    logger.info(f"💾 Saved full checkpoint at step {global_step}")

        epoch += 1

    # Final stats
    total_time = (time.time() - start_time) / 60
    final_loss = total_loss / global_step if global_step > 0 else float("inf")
    final_perplexity = np.exp(min(final_loss, 10))
    avg_tokens_per_sec = tokens_processed / (time.time() - start_time)

    logger.info("=" * 80)
    logger.info(f"✅ GPU {gpu_id} Training Completed!")
    logger.info(f"   Total steps: {global_step}")
    logger.info(f"   Final loss: {final_loss:.4f}")
    logger.info(f"   Final perplexity: {final_perplexity:.2f}")
    logger.info(f"   Total time: {total_time:.1f} minutes")
    logger.info(f"   Average tokens/sec: {avg_tokens_per_sec:.0f}")
    logger.info(f"   Total tokens: {tokens_processed:,}")
    logger.info("=" * 80)


def merge_checkpoints(config: PMAConfig, step: int, logger: logging.Logger):
    """Merge checkpoints using ByteDance PMA strategy"""
    logger.info(f"🔀 Starting checkpoint merge at step {step}")

    checkpoint_dir = Path(config.pma_config["checkpoint_dir"])
    merged_dir = checkpoint_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)

    # Load checkpoints from all GPUs
    checkpoints = []
    for gpu_id in range(config.pma_config["num_gpus"]):
        checkpoint_path = checkpoint_dir / f"gpu{gpu_id}" / f"checkpoint_step{step}.pt"
        if checkpoint_path.exists():
            # FIXED: Use weights_only=False for compatibility
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            checkpoints.append(checkpoint)
            logger.info(f"Loaded checkpoint from GPU {gpu_id}: loss={checkpoint['loss']:.4f}")
        else:
            logger.warning(f"Checkpoint not found for GPU {gpu_id} at step {step}")

    if len(checkpoints) != config.pma_config["num_gpus"]:
        logger.error(
            f"Expected {config.pma_config['num_gpus']} checkpoints, found {len(checkpoints)}"
        )
        return None

    # Merge based on strategy
    strategy = config.pma_config["merge_strategy"]

    if strategy == "sma":  # Simple Moving Average
        logger.info("Using Simple Moving Average (SMA)")
        merged_state_dict = {}
        for key in checkpoints[0]["model_state_dict"].keys():
            tensors = [ckpt["model_state_dict"][key] for ckpt in checkpoints]
            merged_state_dict[key] = torch.stack(tensors).mean(dim=0)

    elif strategy == "wma":  # Weighted Moving Average
        logger.info("Using Weighted Moving Average (WMA) based on loss")
        # Weight by inverse loss
        losses = [ckpt["loss"] for ckpt in checkpoints]
        weights = [1.0 / loss for loss in losses]
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]

        merged_state_dict = {}
        for key in checkpoints[0]["model_state_dict"].keys():
            weighted_sum = sum(
                weights[i] * checkpoints[i]["model_state_dict"][key]
                for i in range(len(checkpoints))
            )
            merged_state_dict[key] = weighted_sum

    elif strategy == "ema":  # Exponential Moving Average
        logger.info("Using Exponential Moving Average (EMA)")
        # For EMA, check if we have a previous merged checkpoint
        prev_merged_path = (
            merged_dir / f'merged_step{step - config.pma_config["merge_frequency"]}.pt'
        )

        if prev_merged_path.exists():
            # FIXED: Use weights_only=False for compatibility
            prev_merged = torch.load(prev_merged_path, map_location="cpu", weights_only=False)
            decay = config.pma_config["ema_decay"]

            # Current average of new checkpoints
            current_avg = {}
            for key in checkpoints[0]["model_state_dict"].keys():
                tensors = [ckpt["model_state_dict"][key] for ckpt in checkpoints]
                current_avg[key] = torch.stack(tensors).mean(dim=0)

            # EMA: new = decay * old + (1 - decay) * current
            merged_state_dict = {}
            for key in current_avg.keys():
                merged_state_dict[key] = (
                    decay * prev_merged["model_state_dict"][key] + (1 - decay) * current_avg[key]
                )
        else:
            # First merge, use SMA
            logger.info("First merge, using SMA instead of EMA")
            merged_state_dict = {}
            for key in checkpoints[0]["model_state_dict"].keys():
                tensors = [ckpt["model_state_dict"][key] for ckpt in checkpoints]
                merged_state_dict[key] = torch.stack(tensors).mean(dim=0)

    # Calculate merged metrics
    avg_loss = np.mean([ckpt["loss"] for ckpt in checkpoints])
    avg_perplexity = np.mean([ckpt["perplexity"] for ckpt in checkpoints])

    # Save merged checkpoint
    merged_checkpoint = {
        "model_state_dict": merged_state_dict,
        "step": step,
        "merge_strategy": strategy,
        "source_losses": [ckpt["loss"] for ckpt in checkpoints],
        "avg_loss": avg_loss,
        "avg_perplexity": avg_perplexity,
        "timestamp": datetime.now().isoformat(),
    }

    merged_path = merged_dir / f"merged_step{step}.pt"
    torch.save(merged_checkpoint, merged_path)

    logger.info(f"✅ Merged checkpoint saved!")
    logger.info(f"   Average loss: {avg_loss:.4f}")
    logger.info(f"   Average perplexity: {avg_perplexity:.2f}")
    logger.info(
        f"   Individual losses: {[f'{loss:.4f}' for loss in merged_checkpoint['source_losses']]}"
    )

    return merged_checkpoint


def main():
    """Main ByteDance PMA training coordinator"""
    logger = logging.getLogger("PMA-Coordinator")

    print("\n" + "=" * 80)
    print("🧠 ByteDance Pre-trained Model Averaging (PMA) Production Training")
    print("=" * 80)

    # Configuration
    config = PMAConfig()

    # Check GPUs
    if torch.cuda.device_count() < config.pma_config["num_gpus"]:
        logger.error(
            f"Need {config.pma_config['num_gpus']} GPUs, found {torch.cuda.device_count()}"
        )
        return

    # Display configuration
    logger.info("📊 Configuration:")
    logger.info(f"   Model: GPT-2 {config.model_config['n_embd']}×{config.model_config['n_layer']}")
    logger.info(
        f"   Parameters: ~{(config.model_config['n_embd'] * config.model_config['n_layer'] * 4) / 1e6:.0f}M"
    )
    logger.info(
        f"   GPUs: {config.pma_config['num_gpus']} × {[torch.cuda.get_device_name(i) for i in range(config.pma_config['num_gpus'])]}"
    )
    logger.info(f"   Total steps: {config.training_config['max_steps']}")
    logger.info(f"   Batch size: {config.training_config['batch_size']} per GPU")
    logger.info(f"   Merge strategy: {config.pma_config['merge_strategy']}")
    logger.info(f"   Merge frequency: Every {config.pma_config['merge_frequency']} steps")
    logger.info("=" * 80)

    # Clean checkpoint directory
    checkpoint_dir = Path(config.pma_config["checkpoint_dir"])
    if checkpoint_dir.exists():
        logger.info(f"Cleaning checkpoint directory: {checkpoint_dir}")
        shutil.rmtree(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Setup multiprocessing
    mp.set_start_method("spawn", force=True)

    # Synchronization primitives
    barrier = mp.Barrier(config.pma_config["num_gpus"])
    merge_ready_queue = mp.Queue()
    merge_complete_event = mp.Event()
    shutdown_event = mp.Event()

    # Start training processes
    processes = []
    logger.info("🚀 Starting independent training on each GPU...")

    for gpu_id in range(config.pma_config["num_gpus"]):
        p = mp.Process(
            target=train_single_gpu,
            args=(gpu_id, config, barrier, merge_ready_queue, merge_complete_event, shutdown_event),
        )
        p.start()
        processes.append(p)
        logger.info(f"Started training process on GPU {gpu_id}")

    # Merge coordinator loop
    try:
        merge_count = 0
        ready_gpus = {}

        while merge_count < (
            config.training_config["max_steps"] // config.pma_config["merge_frequency"]
        ):
            # Wait for GPUs to be ready
            gpu_id, step = merge_ready_queue.get(timeout=600)  # 10 min timeout

            if step not in ready_gpus:
                ready_gpus[step] = []
            ready_gpus[step].append(gpu_id)

            logger.info(f"GPU {gpu_id} ready for merge at step {step}")

            # Check if all GPUs are ready for this step
            if len(ready_gpus[step]) == config.pma_config["num_gpus"]:
                # Perform merge
                merged = merge_checkpoints(config, step, logger)
                merge_count += 1

                # Clear the ready list for this step
                del ready_gpus[step]

                # Signal merge complete
                merge_complete_event.set()

                logger.info(f"Merge {merge_count} completed for step {step}")

    except KeyboardInterrupt:
        logger.info("⚠️ Training interrupted by user")
        shutdown_event.set()

    except Exception as e:
        logger.error(f"Error in merge coordinator: {e}")
        shutdown_event.set()

    # Wait for all processes to complete
    logger.info("Waiting for training processes to complete...")
    for p in processes:
        p.join()

    # Final summary
    logger.info("\n" + "=" * 80)
    logger.info("🎉 ByteDance PMA Training Completed!")
    logger.info("=" * 80)

    # Load and display final merged model stats
    final_merge_step = merge_count * config.pma_config["merge_frequency"]
    final_merged_path = checkpoint_dir / "merged" / f"merged_step{final_merge_step}.pt"

    if final_merged_path.exists():
        # FIXED: Use weights_only=False for compatibility
        final_checkpoint = torch.load(final_merged_path, map_location="cpu", weights_only=False)
        logger.info(f"📊 Final Merged Model Statistics:")
        logger.info(f"   Steps: {final_merge_step}")
        logger.info(f"   Average Loss: {final_checkpoint['avg_loss']:.4f}")
        logger.info(f"   Average Perplexity: {final_checkpoint['avg_perplexity']:.2f}")
        logger.info(f"   Merge Strategy: {final_checkpoint['merge_strategy']}")
        logger.info(f"   Individual GPU Losses: {final_checkpoint['source_losses']}")

    logger.info("\n✅ All done! Check /fast/pma_checkpoints for results.")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
