#!/usr/bin/env python3
"""
Production SEDD Training Script with Ray Distribution
Trains SEDD on Exercism multi-language dataset using Ray cluster
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import ray
import torch
import yaml
from ray import train
from ray.train import Checkpoint, ScalingConfig
from ray.train.torch import TorchTrainer

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT))

from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

from src.data.exercism_dataset import ExercismDataset
from src.data.exercism_loader_v2 import ExercismLoaderV2
from src.models.diffusion import NoiseSchedule
from src.models.sedd_losses import ConcreteScoreNetwork, ScoreEntropyLoss
from src.models.sedd_sampling import SEDDSampler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_loop_per_worker(config):
    """Training loop that runs on each Ray worker"""
    import mlflow
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    # Get rank info
    rank = train.get_context().get_world_rank()
    world_size = train.get_context().get_world_size()
    local_rank = train.get_context().get_local_rank()

    logger.info(f"Worker {rank}/{world_size} starting (local rank: {local_rank})")

    # Setup device
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # Initialize tokenizer
    tokenizer = GPT2TokenizerFast.from_pretrained(config["dataset"]["tokenizer"])
    tokenizer.pad_token = tokenizer.eos_token

    # Create dataset
    logger.info("Loading Exercism dataset...")
    dataset = ExercismDataset(
        languages=config["dataset"]["languages"],
        paradigms=config["dataset"]["paradigms"],
        tokenizer=tokenizer,
        max_length=config["dataset"]["max_length"],
        min_length=config["dataset"]["min_length"],
        cache_dir=config["dataset"]["cache_dir"],
    )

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
        batch_size=config["training"]["batch_size"],
        sampler=train_sampler,
        num_workers=config["dataset"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )

    # Initialize model
    logger.info("Initializing SEDD model...")
    gpt2_config = GPT2Config(
        vocab_size=config["dataset"]["vocab_size"],
        n_positions=config["dataset"]["max_length"],
        n_embd=config["model"]["hidden_size"],
        n_layer=config["model"]["num_layers"],
        n_head=config["model"]["num_heads"],
        n_inner=config["model"]["intermediate_size"],
        resid_pdrop=config["model"]["dropout"],
        embd_pdrop=config["model"]["dropout"],
        attn_pdrop=config["model"]["dropout"],
    )

    # Create base model
    base_model = GPT2LMHeadModel(gpt2_config).to(device)

    # Create score network
    score_network = ConcreteScoreNetwork(
        base_model=base_model,
        vocab_size=config["dataset"]["vocab_size"],
        time_embed_dim=config["sedd"]["score_network"]["time_embed_dim"],
    ).to(device)

    # Wrap with DDP
    score_network = torch.nn.parallel.DistributedDataParallel(
        score_network,
        device_ids=[local_rank],
        output_device=local_rank,
    )

    # Initialize noise schedule
    noise_schedule = NoiseSchedule(
        schedule_type=config["diffusion"]["schedule_type"],
        timesteps=config["diffusion"]["timesteps"],
        vocab_size=config["dataset"]["vocab_size"],
    ).to(device)

    # Initialize loss
    loss_fn = ScoreEntropyLoss(
        noise_schedule=noise_schedule,
        vocab_size=config["dataset"]["vocab_size"],
        parameterization=config["sedd"]["parameterization"],
    )

    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        score_network.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=0.01,
    )

    # Training loop
    global_step = 0
    for epoch in range(100):  # Large number, will checkpoint regularly
        train_sampler.set_epoch(epoch)

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)

            # Sample timesteps
            batch_size = input_ids.shape[0]
            t = torch.randint(0, config["diffusion"]["timesteps"], (batch_size,), device=device)

            # Compute loss
            loss = loss_fn(score_network, input_ids, t)

            # Backward pass
            loss.backward()

            # Gradient accumulation
            if (batch_idx + 1) % config["training"]["gradient_accumulation_steps"] == 0:
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                # Logging
                if global_step % config["training"]["log_every"] == 0:
                    metrics = {
                        "loss": loss.item(),
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "epoch": epoch,
                        "global_step": global_step,
                    }

                    # Report to Ray
                    train.report(metrics)

                    # Log to MLflow if available
                    if rank == 0 and config["logging"]["mlflow"]["tracking_uri"]:
                        try:
                            mlflow.log_metrics(metrics, step=global_step)
                        except:
                            pass

                # Checkpointing
                if global_step % config["training"]["save_every"] == 0 and rank == 0:
                    checkpoint_data = {
                        "model_state_dict": score_network.module.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "global_step": global_step,
                        "epoch": epoch,
                        "config": config,
                    }

                    checkpoint = Checkpoint.from_dict(checkpoint_data)
                    train.report(metrics, checkpoint=checkpoint)

                # Exit if max steps reached
                if global_step >= config["training"]["max_steps"]:
                    logger.info(f"Reached max steps ({global_step})")
                    return


def main():
    parser = argparse.ArgumentParser(description="Train SEDD on Exercism dataset")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sedd_exercism_production.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--ray-address",
        type=str,
        default=None,
        help="Ray cluster address (overrides config)",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run locally without Ray cluster",
    )
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Initialize Ray
    if args.local:
        ray.init()
    else:
        ray_address = args.ray_address or config["ray"]["address"]
        logger.info(f"Connecting to Ray cluster at {ray_address}")
        ray.init(ray_address)

    # Show cluster resources
    logger.info(f"Ray cluster resources: {ray.cluster_resources()}")

    # Setup MLflow tracking
    if config["logging"]["mlflow"]["tracking_uri"]:
        import mlflow

        mlflow.set_tracking_uri(config["logging"]["mlflow"]["tracking_uri"])
        mlflow.set_experiment(config["logging"]["mlflow"]["experiment_name"])

        # Start MLflow run
        with mlflow.start_run(run_name=config["experiment"]["name"]) as run:
            mlflow.log_params(
                {
                    "model_type": config["model"]["type"],
                    "dataset": config["dataset"]["name"],
                    "languages": config["dataset"]["languages"],
                    "batch_size": config["training"]["batch_size"],
                    "learning_rate": config["training"]["learning_rate"],
                    "timesteps": config["diffusion"]["timesteps"],
                }
            )

            # Log config
            mlflow.log_dict(config, "config.yaml")

    # Create Ray trainer
    scaling_config = ScalingConfig(
        num_workers=config["distributed"]["num_workers"],
        use_gpu=config["distributed"]["use_gpu"],
        resources_per_worker=config["distributed"]["resources_per_worker"],
    )

    trainer = TorchTrainer(
        train_loop_per_worker=train_loop_per_worker,
        train_loop_config=config,
        scaling_config=scaling_config,
        run_config=train.RunConfig(
            name=config["experiment"]["name"],
            storage_path=config["checkpoint"]["save_dir"],
        ),
    )

    # Start training
    logger.info("Starting distributed training...")
    result = trainer.fit()

    logger.info(f"Training complete! Final metrics: {result.metrics}")

    # Shutdown Ray
    ray.shutdown()


if __name__ == "__main__":
    main()
