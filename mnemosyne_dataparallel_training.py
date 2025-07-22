import json
import logging
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import mlflow
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    """Main Mnemosyne DataParallel training function"""
    logger.info("🧠 Mnemosyne Distributed Training System Starting")
    logger.info("📌 Using GPT-2 architecture for baseline testing")

    # Check available GPUs
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        logger.info(f"🔥 Found {gpu_count} GPUs")
        for i in range(gpu_count):
            logger.info(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            logger.info(
                f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB"
            )
    else:
        logger.warning("⚠️ No GPUs found, using CPU")

    # Training configuration
    config = {
        "model": {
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
            "layer_norm_epsilon": 1e-5,
            "initializer_range": 0.02,
            "use_cache": True,
        },
        "training": {
            "batch_size": 8,  # Per GPU batch size
            "learning_rate": 5e-5,
            "weight_decay": 0.01,
            "max_steps": 100,  # Total training steps
            "gradient_accumulation_steps": 2,
            "warmup_steps": 10,
        },
        "dataset": {
            "max_length": 512,
            "total_samples": 4000,
        },
        "mlflow": {
            "tracking_uri": "http://mlflow-server.mlflow.svc.cluster.local:5000",
            "experiment_name": "mnemosyne-dataparallel-training",
        },
    }

    # Create tokenizer
    logger.info("📝 Loading tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Create model
    logger.info("🏗️ Creating model...")
    model_config = GPT2Config(**config["model"])
    model = GPT2LMHeadModel(model_config)
    model.gradient_checkpointing_enable()

    # DataParallel for multi-GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.device_count() > 1:
        logger.info(f"🚀 Using DataParallel with {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
    model = model.to(device)

    params = sum(p.numel() for p in model.parameters())
    logger.info(f"🧠 Model created with {params/1e6:.1f}M parameters")

    # Load dataset
    logger.info("📚 Loading WikiText-103 dataset...")
    dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train", streaming=True)

    # Prepare data
    logger.info("📊 Preparing training data...")
    texts = []
    for i, example in enumerate(dataset):
        if len(texts) >= config["dataset"]["total_samples"]:
            break
        if example["text"] and len(example["text"].strip()) > 100:
            texts.append(example["text"])

    logger.info(f"📊 Loaded {len(texts)} text samples")

    # Tokenize and create batches
    logger.info("🔤 Tokenizing texts...")
    all_input_ids = []
    for text in tqdm(texts, desc="Tokenizing"):
        encoding = tokenizer(
            text,
            truncation=True,
            max_length=config["dataset"]["max_length"],
            padding=False,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].squeeze()
        if len(input_ids) >= 50:
            all_input_ids.append(input_ids)

    # Create batches
    effective_batch_size = (
        config["training"]["batch_size"] * torch.cuda.device_count()
        if torch.cuda.is_available()
        else config["training"]["batch_size"]
    )
    batches = []

    for i in range(0, len(all_input_ids), effective_batch_size):
        batch_input_ids = all_input_ids[i : i + effective_batch_size]

        # Pad to batch size if needed
        while len(batch_input_ids) < effective_batch_size and all_input_ids:
            batch_input_ids.append(all_input_ids[i % len(all_input_ids)])

        # Pad sequences within batch
        max_len = max(len(seq) for seq in batch_input_ids)
        padded_batch = []

        for seq in batch_input_ids:
            if len(seq) < max_len:
                padded = torch.cat([seq, torch.full((max_len - len(seq),), tokenizer.pad_token_id)])
            else:
                padded = seq[:max_len]
            padded_batch.append(padded)

        batch_tensor = torch.stack(padded_batch).to(device)
        batches.append(batch_tensor)

    logger.info(f"🧠 Created {len(batches)} batches")

    # Create optimizer and scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    scheduler = CosineAnnealingLR(optimizer, T_max=config["training"]["max_steps"])
    scaler = GradScaler()

    # Setup MLflow
    try:
        mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(config["mlflow"]["experiment_name"])

        run = mlflow.start_run(
            run_name=f"mnemosyne_dataparallel_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )

        # Log configuration
        mlflow.log_params(
            {
                "model_size": f"{config['model']['n_embd']}x{config['model']['n_layer']}",
                "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                "batch_size_per_gpu": config["training"]["batch_size"],
                "effective_batch_size": effective_batch_size,
                "total_samples": config["dataset"]["total_samples"],
                "learning_rate": config["training"]["learning_rate"],
                "training_system": "mnemosyne-dataparallel",
                "gradient_accumulation_steps": config["training"]["gradient_accumulation_steps"],
            }
        )
    except Exception as e:
        logger.warning(f"MLflow setup failed: {e}")
        run = None

    # Training loop
    logger.info("🚀 Starting training...")
    model.train()
    start_time = time.time()

    global_step = 0
    total_loss = 0
    total_tokens = 0

    for epoch in range(10):  # Max epochs
        for batch_idx, batch in enumerate(batches):
            if global_step >= config["training"]["max_steps"]:
                break

            with autocast():
                outputs = model(batch, labels=batch)
                loss = outputs.loss

                # Average loss across GPUs if using DataParallel
                if torch.cuda.device_count() > 1:
                    loss = loss.mean()

                # Scale loss by gradient accumulation steps
                loss = loss / config["training"]["gradient_accumulation_steps"]

            scaler.scale(loss).backward()

            # Gradient accumulation
            if (batch_idx + 1) % config["training"]["gradient_accumulation_steps"] == 0:
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

                global_step += 1
                total_loss += loss.item() * config["training"]["gradient_accumulation_steps"]
                total_tokens += batch.numel()

                # Logging
                if global_step % 10 == 0:
                    elapsed = (time.time() - start_time) / 60
                    avg_loss = total_loss / global_step
                    perplexity = np.exp(min(avg_loss, 10))  # Cap at 10 to avoid overflow
                    tokens_per_sec = total_tokens / (time.time() - start_time)

                    # ByteDance-style GPU metrics
                    if torch.cuda.is_available():
                        gpu_mem = sum(
                            torch.cuda.memory_allocated(i) / 1024**3
                            for i in range(torch.cuda.device_count())
                        )
                        gpu_util = []
                        for i in range(torch.cuda.device_count()):
                            gpu_util.append(
                                f"GPU{i}: {torch.cuda.memory_allocated(i) / 1024**3:.1f}GB"
                            )
                        gpu_info = f", {' | '.join(gpu_util)}"
                    else:
                        gpu_info = ""

                    logger.info(
                        f"🧠 Step {global_step}/{config['training']['max_steps']}: "
                        f"Loss {avg_loss:.4f}, Perplexity {perplexity:.2f}, "
                        f"Tokens/sec {tokens_per_sec:.0f}{gpu_info}, "
                        f"Time {elapsed:.1f}m"
                    )

                    # MLflow logging with perplexity
                    if run:
                        mlflow.log_metrics(
                            {
                                "loss": avg_loss,
                                "perplexity": perplexity,
                                "tokens_per_second": tokens_per_sec,
                                "learning_rate": scheduler.get_last_lr()[0],
                                "gpu_memory_gb": gpu_mem if torch.cuda.is_available() else 0,
                            },
                            step=global_step,
                        )

        if global_step >= config["training"]["max_steps"]:
            break

    # Training completed
    total_time = (time.time() - start_time) / 60
    final_loss = total_loss / global_step
    final_perplexity = np.exp(min(final_loss, 10))
    avg_tokens_per_sec = total_tokens / (time.time() - start_time)

    # ByteDance-style efficiency metrics
    if torch.cuda.is_available():
        total_gpu_mem = sum(
            torch.cuda.get_device_properties(i).total_memory / 1024**3
            for i in range(torch.cuda.device_count())
        )
        peak_gpu_util = (
            sum(
                torch.cuda.max_memory_allocated(i)
                / torch.cuda.get_device_properties(i).total_memory
                * 100
                for i in range(torch.cuda.device_count())
            )
            / torch.cuda.device_count()
        )
    else:
        total_gpu_mem = 0
        peak_gpu_util = 0

    logger.info("=" * 80)
    logger.info("🎉 MNEMOSYNE DATAPARALLEL TRAINING COMPLETED")
    logger.info("=" * 80)
    logger.info(f"📊 Training Summary:")
    logger.info(
        f"   Model: GPT-2 {config['model']['n_embd']}x{config['model']['n_layer']} ({params/1e6:.1f}M params)"
    )
    logger.info(
        f"   GPU Configuration: {torch.cuda.device_count() if torch.cuda.is_available() else 0} GPUs ({total_gpu_mem:.1f}GB total)"
    )
    logger.info(f"   Dataset: WikiText-103 ({config['dataset']['total_samples']} samples)")
    logger.info(
        f"   Batch Size: {config['training']['batch_size']} per GPU × {torch.cuda.device_count() if torch.cuda.is_available() else 1} GPUs"
    )
    logger.info(f"   ")
    logger.info(f"   Performance Metrics:")
    logger.info(f"   ├─ Total steps: {global_step}")
    logger.info(f"   ├─ Total tokens: {total_tokens:,}")
    logger.info(f"   ├─ Training time: {total_time:.1f} minutes ({total_time/60:.2f} hours)")
    logger.info(f"   ├─ Tokens/second: {avg_tokens_per_sec:.0f}")
    logger.info(f"   └─ GPU efficiency: {peak_gpu_util:.1f}% peak utilization")
    logger.info(f"   ")
    logger.info(f"   Quality Metrics:")
    logger.info(f"   ├─ Final loss: {final_loss:.4f}")
    logger.info(f"   ├─ Final perplexity: {final_perplexity:.2f}")
    logger.info(f"   └─ Loss reduction: {((10.83 - final_loss) / 10.83 * 100):.1f}% from baseline")
    logger.info("=" * 80)

    # Log final metrics
    if run:
        mlflow.log_metrics(
            {
                "final_loss": final_loss,
                "final_perplexity": final_perplexity,
                "total_steps": global_step,
                "total_tokens": total_tokens,
                "total_training_time_minutes": total_time,
                "average_tokens_per_second": avg_tokens_per_sec,
                "gpu_utilization_efficiency": peak_gpu_util,
                "total_gpu_memory_gb": total_gpu_mem,
                "loss_reduction_percent": ((10.83 - final_loss) / 10.83 * 100),
            }
        )
        mlflow.end_run()

    logger.info("✅ Mnemosyne DataParallel training completed successfully!")


if __name__ == "__main__":
    main()
