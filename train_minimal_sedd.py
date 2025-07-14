#!/usr/bin/env python3
"""
Minimal SEDD Training Script
Quick test to verify Ray cluster and GPU setup
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import ray
import torch
from ray import train
from ray.train import Checkpoint, ScalingConfig
from ray.train.torch import TorchTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_loop_per_worker(config):
    """Minimal training loop for testing"""
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import GPT2Config, GPT2LMHeadModel

    # Get worker info
    rank = train.get_context().get_world_rank()
    world_size = train.get_context().get_world_size()
    local_rank = train.get_context().get_local_rank()

    # Setup device
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    logger.info(f"Worker {rank}/{world_size} using device: {device}")

    # Load minimal dataset
    dataset_path = Path("data/minimal_unified_dataset.json")
    if dataset_path.exists():
        with open(dataset_path, "r") as f:
            data = json.load(f)
        logger.info(f"Loaded {len(data['samples'])} samples")
    else:
        # Create dummy data if file doesn't exist
        logger.info("Creating dummy data...")
        vocab_size = 50257
        seq_length = 512
        num_samples = 100

        input_ids = torch.randint(0, vocab_size, (num_samples, seq_length))
        attention_mask = torch.ones_like(input_ids)

        dataset = TensorDataset(input_ids, attention_mask)

    if dataset_path.exists():
        # Convert loaded data to tensors
        input_ids = torch.tensor([s["input_ids"] for s in data["samples"]])
        attention_mask = torch.tensor([s["attention_mask"] for s in data["samples"]])
        dataset = TensorDataset(input_ids, attention_mask)

    # Create distributed sampler
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
    )

    # Create dataloader
    train_loader = DataLoader(
        dataset,
        batch_size=4,  # Small batch for testing
        sampler=train_sampler,
        num_workers=0,
        pin_memory=True,
    )

    # Initialize small model
    logger.info(f"Worker {rank}: Initializing model...")
    gpt2_config = GPT2Config(
        vocab_size=50257,
        n_positions=512,
        n_embd=256,  # Small for testing
        n_layer=6,  # Small for testing
        n_head=8,
        n_inner=1024,
    )

    model = GPT2LMHeadModel(gpt2_config).to(device)

    # Wrap with DDP
    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[local_rank] if torch.cuda.is_available() else None,
        output_device=local_rank if torch.cuda.is_available() else None,
    )

    # Initialize optimizer
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)

    # Training loop
    logger.info(f"Worker {rank}: Starting training...")

    for epoch in range(3):  # Just 3 epochs for testing
        train_sampler.set_epoch(epoch)

        for batch_idx, (input_ids, attention_mask) in enumerate(train_loader):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)

            loss = outputs.loss

            # Backward pass
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            # Report metrics
            if batch_idx % 5 == 0:
                metrics = {
                    "loss": loss.item(),
                    "epoch": epoch,
                    "batch": batch_idx,
                    "device": str(device),
                }

                train.report(metrics)

                logger.info(
                    f"Worker {rank} - Epoch {epoch}, Batch {batch_idx}: " f"loss={loss.item():.4f}"
                )

        logger.info(f"Worker {rank}: Epoch {epoch} complete")

    logger.info(f"Worker {rank}: Training complete!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ray-address", type=str, default="ray://<gpu-host>:30001")
    parser.add_argument("--mlflow-uri", type=str, default="http://<gpu-host>:30500")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--use-gpu", action="store_true", default=True)
    args = parser.parse_args()

    logger.info("🚀 Starting Minimal SEDD Training Test")

    # Initialize Ray
    if args.ray_address and args.ray_address != "local":
        logger.info(f"Connecting to Ray cluster at {args.ray_address}")
        ray.init(address=args.ray_address)
    else:
        logger.info("Using local Ray")
        ray.init()

    # Show cluster resources
    resources = ray.cluster_resources()
    logger.info(f"Ray cluster resources: {resources}")

    # Create Ray trainer
    scaling_config = ScalingConfig(
        num_workers=args.num_workers,
        use_gpu=args.use_gpu,
        resources_per_worker={
            "CPU": 2,
            "GPU": 1 if args.use_gpu else 0,
        },
    )

    trainer = TorchTrainer(
        train_loop_per_worker=train_loop_per_worker,
        train_loop_config={
            "test": True,
            "mlflow_uri": args.mlflow_uri,
        },
        scaling_config=scaling_config,
        run_config=train.RunConfig(
            name=f"minimal_sedd_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        ),
    )

    # Start training
    logger.info("🎯 Starting distributed training test...")
    result = trainer.fit()

    logger.info(f"✅ Training test complete! Final metrics: {result.metrics}")

    # Cleanup
    ray.shutdown()


if __name__ == "__main__":
    main()
