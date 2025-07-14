#!/usr/bin/env python3
"""
SEDD Phase 1 Training - Ray Cluster Version
Distributed training on Kubernetes Ray cluster with GPU support
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import ray
import yaml
from ray import train
from ray.train import Checkpoint, ScalingConfig
from ray.train.torch import TorchTrainer

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_func(config):
    """Training function that runs on each Ray worker"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

    from src.data.exercism_dataset import ExercismDataset

    # Import our modules
    from src.models.diffusion import NoiseSchedule
    from src.models.sedd_losses import ConcreteScoreNetwork
    from src.models.sedd_sampling import SEDDSampler

    # Get worker info
    rank = train.get_context().get_world_rank()
    world_size = train.get_context().get_world_size()
    local_rank = train.get_context().get_local_rank()

    # Setup device
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    logger.info(f"Worker {rank}/{world_size} using device: {device}")

    # Initialize tokenizer
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Create dataset
    logger.info(f"Worker {rank}: Loading Exercism dataset...")
    train_dataset = ExercismDataset(
        languages=config["dataset"]["languages"],
        paradigms=config["dataset"]["paradigms"],
        tokenizer=tokenizer,
        max_length=config["dataset"]["max_length"],
        min_length=config["dataset"]["min_length"],
        cache_dir=config["dataset"]["cache_dir"],
        split="train",
    )

    # Create distributed sampler
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
    )

    # Create dataloader
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        sampler=train_sampler,
        num_workers=config["dataset"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )

    # Initialize model
    logger.info(f"Worker {rank}: Initializing SEDD model...")
    gpt2_config = GPT2Config(
        vocab_size=config["model"]["vocab_size"],
        n_positions=config["model"]["max_position_embeddings"],
        n_embd=config["model"]["hidden_size"],
        n_layer=config["model"]["num_layers"],
        n_head=config["model"]["num_heads"],
        n_inner=config["model"]["intermediate_size"],
        resid_pdrop=config["model"]["dropout"],
        embd_pdrop=config["model"]["dropout"],
        attn_pdrop=config["model"]["dropout"],
    )

    base_model = GPT2LMHeadModel(gpt2_config)

    # Create score network
    score_network = ConcreteScoreNetwork(
        backbone=base_model,
        vocab_size=config["model"]["vocab_size"],
        hidden_size=config["model"]["hidden_size"],
        time_embed_dim=config["sedd"]["score_network"]["time_embed_dim"],
    ).to(device)

    # Wrap with DDP
    score_network = torch.nn.parallel.DistributedDataParallel(
        score_network,
        device_ids=[local_rank] if torch.cuda.is_available() else None,
        output_device=local_rank if torch.cuda.is_available() else None,
    )

    # Initialize noise schedule
    noise_schedule = NoiseSchedule(
        schedule_type=config["diffusion"]["schedule_type"],
        timesteps=config["diffusion"]["timesteps"],
        vocab_size=config["model"]["vocab_size"],
    ).to(device)

    # Initialize optimizer
    optimizer = optim.AdamW(
        score_network.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=0.01,
    )

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["training"]["max_steps"],
        eta_min=config["training"]["lr_min"],
    )

    # Mixed precision
    scaler = (
        torch.cuda.amp.GradScaler()
        if config["training"]["fp16"] and torch.cuda.is_available()
        else None
    )

    # Training loop
    global_step = 0
    epoch = 0

    while global_step < config["training"]["max_steps"]:
        epoch += 1
        train_sampler.set_epoch(epoch)

        for batch_idx, batch in enumerate(
            tqdm(train_loader, desc=f"Epoch {epoch}", disable=rank != 0)
        ):
            input_ids = batch["input_ids"].to(device)

            # Sample timesteps
            batch_size = input_ids.shape[0]
            t = torch.randint(0, config["diffusion"]["timesteps"], (batch_size,), device=device)

            # Forward pass
            with torch.cuda.amp.autocast() if scaler else torch.no_grad():
                # Compute scores
                scores = score_network(input_ids, t)

                # Simple cross-entropy loss as placeholder
                # TODO: Implement full score entropy loss
                loss = F.cross_entropy(
                    scores.reshape(-1, config["model"]["vocab_size"]), input_ids.reshape(-1)
                )

            # Backward pass
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            # Gradient accumulation
            if (batch_idx + 1) % config["training"]["gradient_accumulation_steps"] == 0:
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

                # Logging
                if global_step % config["training"]["log_every"] == 0 and rank == 0:
                    metrics = {
                        "loss": loss.item(),
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "epoch": epoch,
                        "global_step": global_step,
                    }

                    # Report to Ray
                    train.report(metrics)

                    logger.info(
                        f"Step {global_step}: loss={loss.item():.4f}, "
                        f"lr={optimizer.param_groups[0]['lr']:.2e}"
                    )

                # Checkpointing
                if global_step % config["training"]["save_every"] == 0 and rank == 0:
                    checkpoint_data = {
                        "model_state_dict": score_network.module.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "global_step": global_step,
                        "epoch": epoch,
                    }

                    checkpoint = Checkpoint.from_dict(checkpoint_data)
                    train.report(metrics, checkpoint=checkpoint)
                    logger.info(f"Checkpoint saved at step {global_step}")

                # Check if done
                if global_step >= config["training"]["max_steps"]:
                    logger.info(f"Worker {rank}: Reached maximum steps!")
                    return

        logger.info(f"Worker {rank}: Epoch {epoch} complete")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sedd_phase1_20250713_195124.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--ray-address", type=str, default="ray://<gpu-host>:30001", help="Ray cluster address"
    )
    parser.add_argument("--num-workers", type=int, default=2, help="Number of workers")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Update config for cluster
    config["ray"]["address"] = args.ray_address
    config["distributed"]["num_workers"] = args.num_workers

    logger.info(f"🚀 Launching SEDD Phase 1 Training on Ray Cluster")
    logger.info(f"📊 Experiment: {config['experiment']['name']}")
    logger.info(f"🔧 Model: {config['model']['type']}")
    logger.info(
        f"📚 Dataset: {config['dataset']['name']} with {len(config['dataset']['languages'])} languages"
    )
    logger.info(f"🎯 Training for {config['training']['max_steps']} steps")
    logger.info(f"☁️  Ray cluster: {args.ray_address}")
    logger.info(f"👥 Workers: {args.num_workers}")

    # Initialize Ray
    logger.info("Connecting to Ray cluster...")
    ray.init(address=args.ray_address)

    # Show cluster resources
    resources = ray.cluster_resources()
    logger.info(f"Ray cluster resources: {resources}")

    # Create necessary directories
    os.makedirs(config["checkpoint"]["save_dir"], exist_ok=True)
    os.makedirs(config["logging"]["log_dir"], exist_ok=True)

    # Save config
    config_save_path = Path(config["logging"]["log_dir"]) / "cluster_training_config.yaml"
    with open(config_save_path, "w") as f:
        yaml.dump(config, f, indent=2)
    logger.info(f"💾 Config saved to {config_save_path}")

    # Create Ray trainer
    scaling_config = ScalingConfig(
        num_workers=args.num_workers,
        use_gpu=True,
        resources_per_worker={
            "CPU": 4,
            "GPU": 1,
        },
    )

    trainer = TorchTrainer(
        train_loop_per_worker=train_func,
        train_loop_config=config,
        scaling_config=scaling_config,
        run_config=train.RunConfig(
            name=config["experiment"]["name"],
            storage_path=config["checkpoint"]["save_dir"],
            checkpoint_config=train.CheckpointConfig(
                num_to_keep=config["checkpoint"]["keep_last_n"],
            ),
        ),
    )

    # Start training
    logger.info("🎯 Starting distributed training...")
    result = trainer.fit()

    logger.info(f"✅ Training complete! Final metrics: {result.metrics}")

    # Shutdown Ray
    ray.shutdown()


if __name__ == "__main__":
    main()
