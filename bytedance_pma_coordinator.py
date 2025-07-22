"""
ByteDance Pre-trained Model Averaging (PMA) Coordinator

This implements the full ByteDance PMA strategy:
1. Train multiple models independently on different GPUs
2. Use constant learning rate periods for better averaging
3. Merge checkpoints periodically using EMA/SMA
4. Handle instabilities through PMA-init recovery
"""

import json
import logging
import multiprocessing as mp
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlflow
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ByteDancePMAConfig:
    """Configuration for ByteDance PMA training"""

    def __init__(self):
        # Model configuration
        self.model_config = {
            "vocab_size": 50257,
            "n_positions": 1024,
            "n_ctx": 1024,
            "n_embd": 768,  # Smaller for PMA demonstration
            "n_layer": 12,
            "n_head": 12,
            "activation_function": "gelu_new",
            "resid_pdrop": 0.1,
            "embd_pdrop": 0.1,
            "attn_pdrop": 0.1,
            "use_cache": False,
        }

        # PMA specific settings
        self.pma_config = {
            "num_models": 2,  # One per GPU
            "merge_frequency": 50,  # Steps between merges
            "merge_strategy": "ema",  # 'ema', 'sma', or 'wma'
            "ema_decay": 0.999,
            "constant_lr_periods": True,  # ByteDance key insight
            "lr_constant_steps": 25,  # Steps before LR decay
            "pma_init_recovery": True,  # Auto-recovery from instabilities
            "instability_threshold": 2.0,  # Loss spike threshold
        }

        # Training configuration
        self.training_config = {
            "batch_size": 16,
            "learning_rate": 5e-4,
            "weight_decay": 0.01,
            "max_steps": 500,
            "warmup_steps": 50,
            "gradient_checkpointing": True,
            "gradient_accumulation_steps": 2,
            "max_grad_norm": 1.0,
        }

        # Infrastructure
        self.infra_config = {
            "checkpoint_dir": "/fast/pma_checkpoints",
            "mlflow_tracking_uri": "http://mlflow-server.mlflow.svc.cluster.local:5000",
            "mlflow_experiment": "bytedance-pma-training",
        }


def train_single_model(
    gpu_id: int,
    config: ByteDancePMAConfig,
    barrier: mp.Barrier,
    merge_event: mp.Event,
    stop_event: mp.Event,
):
    """Train a single model on a specific GPU"""

    # Set up process-specific logging
    process_logger = logging.getLogger(f"Model-GPU{gpu_id}")
    process_logger.info(f"🚀 Starting training on GPU {gpu_id}")

    # Set CUDA device
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")

    # Create model
    model_config = GPT2Config(**config.model_config)
    model = GPT2LMHeadModel(model_config).to(device)

    if config.training_config["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()

    params = sum(p.numel() for p in model.parameters())
    process_logger.info(f"📊 Model on GPU {gpu_id}: {params/1e6:.1f}M parameters")

    # Create tokenizer and load data
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Load dataset (each model gets same data but different random seeds)
    torch.manual_seed(42 + gpu_id)  # Different seed per model
    np.random.seed(42 + gpu_id)

    dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train", streaming=True)

    # Prepare batches (simplified for demo)
    process_logger.info("📚 Preparing training data...")
    texts = []
    for i, example in enumerate(dataset):
        if len(texts) >= 2000:  # Smaller dataset for demo
            break
        if example["text"] and len(example["text"].strip()) > 100:
            texts.append(example["text"])

    # Create batches
    batches = prepare_batches(texts, tokenizer, config.training_config["batch_size"], device)
    process_logger.info(f"📦 Created {len(batches)} batches")

    # Optimizer with ByteDance constant LR periods
    optimizer = AdamW(
        model.parameters(),
        lr=config.training_config["learning_rate"],
        weight_decay=config.training_config["weight_decay"],
        betas=(0.9, 0.95),
    )

    # Custom scheduler for constant LR periods
    if config.pma_config["constant_lr_periods"]:
        scheduler = get_constant_lr_scheduler(
            optimizer, config.pma_config["lr_constant_steps"], config.training_config["max_steps"]
        )
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=config.training_config["max_steps"])

    # Training state
    global_step = 0
    total_loss = 0
    best_loss = float("inf")
    checkpoint_path = Path(config.infra_config["checkpoint_dir"]) / f"model_gpu{gpu_id}"
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    # Ensure merged directory exists
    merged_path = Path(config.infra_config["checkpoint_dir"]) / "merged"
    merged_path.mkdir(parents=True, exist_ok=True)

    # MLflow tracking
    mlflow.set_tracking_uri(config.infra_config["mlflow_tracking_uri"])
    mlflow.set_experiment(config.infra_config["mlflow_experiment"])
    run = mlflow.start_run(
        run_name=f"pma_model_gpu{gpu_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )

    # Training loop
    process_logger.info("🏃 Starting training loop...")
    model.train()

    for epoch in range(10):  # Max epochs
        for batch_idx, batch in enumerate(batches):
            if stop_event.is_set() or global_step >= config.training_config["max_steps"]:
                break

            # Forward pass
            outputs = model(batch, labels=batch)
            loss = outputs.loss / config.training_config["gradient_accumulation_steps"]
            loss.backward()

            # Gradient accumulation
            if (batch_idx + 1) % config.training_config["gradient_accumulation_steps"] == 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.training_config["max_grad_norm"]
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                global_step += 1
                total_loss += loss.item() * config.training_config["gradient_accumulation_steps"]

                # Logging
                if global_step % 10 == 0:
                    avg_loss = total_loss / global_step
                    perplexity = np.exp(min(avg_loss, 10))
                    current_lr = scheduler.get_last_lr()[0]

                    process_logger.info(
                        f"GPU{gpu_id} Step {global_step}: Loss {avg_loss:.4f}, "
                        f"Perplexity {perplexity:.2f}, LR {current_lr:.6f}"
                    )

                    mlflow.log_metrics(
                        {
                            f"loss_gpu{gpu_id}": avg_loss,
                            f"perplexity_gpu{gpu_id}": perplexity,
                            f"lr_gpu{gpu_id}": current_lr,
                        },
                        step=global_step,
                    )

                # Check for instability (ByteDance PMA-init recovery)
                if (
                    global_step > 0
                    and config.pma_config["pma_init_recovery"]
                    and avg_loss > best_loss * config.pma_config["instability_threshold"]
                ):
                    process_logger.warning(
                        f"⚠️ Instability detected! Loss spike: {avg_loss:.4f} > {best_loss * config.pma_config['instability_threshold']:.4f}"
                    )
                    merge_event.set()  # Trigger emergency merge

                best_loss = min(best_loss, avg_loss)

                # Save checkpoint for merging
                if global_step % config.pma_config["merge_frequency"] == 0:
                    checkpoint = {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "global_step": global_step,
                        "loss": avg_loss,
                        "gpu_id": gpu_id,
                    }
                    torch.save(checkpoint, checkpoint_path / f"checkpoint_step_{global_step}.pt")
                    process_logger.info(f"💾 Saved checkpoint at step {global_step}")

                    # Signal ready for merge
                    barrier.wait()

                    # Wait for merge to complete
                    while merge_event.is_set():
                        time.sleep(0.1)

                    # Load merged weights if available
                    merged_path = (
                        Path(config.infra_config["checkpoint_dir"])
                        / "merged"
                        / f"merged_step_{global_step}.pt"
                    )
                    if merged_path.exists():
                        process_logger.info(f"📥 Loading merged weights from step {global_step}")
                        merged_checkpoint = torch.load(merged_path, map_location=device)
                        model.load_state_dict(merged_checkpoint["model_state_dict"])

    process_logger.info(f"✅ Training completed on GPU {gpu_id}")
    mlflow.end_run()


def merge_checkpoints(config: ByteDancePMAConfig, step: int):
    """Merge checkpoints using ByteDance PMA strategy"""
    logger.info(f"🔀 Starting checkpoint merge at step {step}")

    checkpoint_dir = Path(config.infra_config["checkpoint_dir"])
    merged_dir = checkpoint_dir / "merged"
    merged_dir.mkdir(exist_ok=True)

    # Load all checkpoints
    checkpoints = []
    for gpu_id in range(config.pma_config["num_models"]):
        checkpoint_path = checkpoint_dir / f"model_gpu{gpu_id}" / f"checkpoint_step_{step}.pt"
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            checkpoints.append(checkpoint)

    if len(checkpoints) < config.pma_config["num_models"]:
        logger.warning(
            f"⚠️ Only found {len(checkpoints)} checkpoints, expected {config.pma_config['num_models']}"
        )
        return

    # Merge strategy
    strategy = config.pma_config["merge_strategy"]

    if strategy == "sma":  # Simple Moving Average
        merged_state_dict = {}
        for key in checkpoints[0]["model_state_dict"].keys():
            merged_state_dict[key] = torch.stack(
                [ckpt["model_state_dict"][key] for ckpt in checkpoints]
            ).mean(dim=0)

    elif strategy == "wma":  # Weighted Moving Average (based on loss)
        # Weight by inverse loss
        losses = [ckpt["loss"] for ckpt in checkpoints]
        weights = [1.0 / loss for loss in losses]
        weights = [w / sum(weights) for w in weights]  # Normalize

        merged_state_dict = {}
        for key in checkpoints[0]["model_state_dict"].keys():
            merged_state_dict[key] = sum(
                weights[i] * checkpoints[i]["model_state_dict"][key]
                for i in range(len(checkpoints))
            )

    elif strategy == "ema":  # Exponential Moving Average
        # For EMA, we need historical merged checkpoint
        prev_merged_path = (
            merged_dir / f"merged_step_{step - config.pma_config['merge_frequency']}.pt"
        )
        if prev_merged_path.exists():
            prev_merged = torch.load(prev_merged_path, map_location="cpu")
            decay = config.pma_config["ema_decay"]

            # EMA: new = decay * old + (1 - decay) * current_average
            current_avg = {}
            for key in checkpoints[0]["model_state_dict"].keys():
                current_avg[key] = torch.stack(
                    [ckpt["model_state_dict"][key] for ckpt in checkpoints]
                ).mean(dim=0)

            merged_state_dict = {}
            for key in current_avg.keys():
                merged_state_dict[key] = (
                    decay * prev_merged["model_state_dict"][key] + (1 - decay) * current_avg[key]
                )
        else:
            # First merge, use SMA
            merged_state_dict = {}
            for key in checkpoints[0]["model_state_dict"].keys():
                merged_state_dict[key] = torch.stack(
                    [ckpt["model_state_dict"][key] for ckpt in checkpoints]
                ).mean(dim=0)

    # Save merged checkpoint
    merged_checkpoint = {
        "model_state_dict": merged_state_dict,
        "step": step,
        "merge_strategy": strategy,
        "source_losses": [ckpt["loss"] for ckpt in checkpoints],
        "average_loss": np.mean([ckpt["loss"] for ckpt in checkpoints]),
    }

    torch.save(merged_checkpoint, merged_dir / f"merged_step_{step}.pt")
    logger.info(
        f"✅ Merged checkpoint saved with average loss: {merged_checkpoint['average_loss']:.4f}"
    )


def prepare_batches(texts: List[str], tokenizer, batch_size: int, device) -> List[torch.Tensor]:
    """Prepare batches for training"""
    all_input_ids = []

    for text in texts:
        encoding = tokenizer(
            text, truncation=True, max_length=512, padding=False, return_tensors="pt"
        )
        input_ids = encoding["input_ids"].squeeze()
        if len(input_ids) >= 50:
            all_input_ids.append(input_ids)

    # Create batches
    batches = []
    for i in range(0, len(all_input_ids), batch_size):
        batch_ids = all_input_ids[i : i + batch_size]
        if len(batch_ids) < batch_size:
            continue

        # Pad sequences
        max_len = max(len(seq) for seq in batch_ids)
        padded_batch = []
        for seq in batch_ids:
            if len(seq) < max_len:
                padded = torch.cat([seq, torch.full((max_len - len(seq),), tokenizer.pad_token_id)])
            else:
                padded = seq[:max_len]
            padded_batch.append(padded)

        batch_tensor = torch.stack(padded_batch).to(device)
        batches.append(batch_tensor)

    return batches


def get_constant_lr_scheduler(optimizer, constant_steps: int, total_steps: int):
    """ByteDance constant LR scheduler"""

    def lr_lambda(step):
        if step < constant_steps:
            return 1.0  # Constant LR
        else:
            # Cosine decay after constant period
            progress = (step - constant_steps) / (total_steps - constant_steps)
            return 0.5 * (1.0 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main():
    """Main ByteDance PMA coordinator"""
    logger.info("🧠 ByteDance Pre-trained Model Averaging (PMA) Training")
    logger.info("=" * 80)

    # Configuration
    config = ByteDancePMAConfig()

    # Check GPUs
    if torch.cuda.device_count() < config.pma_config["num_models"]:
        logger.error(
            f"❌ Need {config.pma_config['num_models']} GPUs, found {torch.cuda.device_count()}"
        )
        return

    logger.info(f"📊 Configuration:")
    logger.info(f"   Models: {config.pma_config['num_models']} independent models")
    logger.info(
        f"   GPUs: {[f'{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f}GB)' for i in range(torch.cuda.device_count())]}"
    )
    logger.info(f"   Merge Strategy: {config.pma_config['merge_strategy']}")
    logger.info(f"   Merge Frequency: Every {config.pma_config['merge_frequency']} steps")
    logger.info(
        f"   Constant LR: {config.pma_config['constant_lr_periods']} ({config.pma_config['lr_constant_steps']} steps)"
    )
    logger.info("=" * 80)

    # Set up multiprocessing
    mp.set_start_method("spawn", force=True)

    # Synchronization primitives
    barrier = mp.Barrier(config.pma_config["num_models"])
    merge_event = mp.Event()
    stop_event = mp.Event()

    # Start training processes
    processes = []
    for gpu_id in range(config.pma_config["num_models"]):
        p = mp.Process(
            target=train_single_model, args=(gpu_id, config, barrier, merge_event, stop_event)
        )
        p.start()
        processes.append(p)
        logger.info(f"🚀 Started training process on GPU {gpu_id}")

    # Merge coordinator loop
    try:
        for step in range(
            config.pma_config["merge_frequency"],
            config.training_config["max_steps"] + 1,
            config.pma_config["merge_frequency"],
        ):
            # Wait for all models to reach checkpoint
            logger.info(f"⏳ Waiting for models to reach step {step}...")
            time.sleep(5)  # Give models time to save

            # Perform merge
            merge_event.set()
            merge_checkpoints(config, step)
            merge_event.clear()

            logger.info(f"✅ Merge completed for step {step}")

    except KeyboardInterrupt:
        logger.info("⚠️ Training interrupted by user")
        stop_event.set()

    # Wait for all processes to complete
    for p in processes:
        p.join()

    logger.info("🎉 ByteDance PMA training completed!")


if __name__ == "__main__":
    main()
