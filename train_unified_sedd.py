#!/usr/bin/env python3
"""
Unified SEDD Training Script
Trains on code, conversations, and text data with Ray distributed training
"""

import argparse
import logging
import os
import sys
from datetime import datetime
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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_training_config():
    """Create comprehensive training configuration"""
    return {
        "experiment": {
            "name": f"sedd_unified_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "description": "Unified SEDD training with code, conversations, and text",
            "phase": "unified",
            "tags": ["sedd", "unified", "multi-task"],
        },
        "model": {
            "type": "sedd_unified",
            "vocab_size": 50257,
            "hidden_size": 1024,  # Larger for multi-task
            "num_layers": 24,
            "num_heads": 16,
            "intermediate_size": 4096,
            "dropout": 0.1,
            "max_position_embeddings": 1024,  # Longer context
            # Memory configuration (Phase 2+)
            "memory_enabled": False,  # Enable in later phases
            "titans_config": None,
        },
        "diffusion": {
            "timesteps": 1000,
            "schedule_type": "uniform",
            "beta_start": 0.0001,
            "beta_end": 0.02,
            "discrete": True,
        },
        "sedd": {
            "loss_type": "score_entropy",
            "parameterization": "ratio",
            "score_network": {
                "time_embed_dim": 256,
                "use_concrete_score": True,
                "normalize_ratios": True,
            },
            "sampling": {
                "method": "tweedie",
                "tau_leaping": True,
                "predictor_steps": 100,
            },
        },
        "dataset": {
            "type": "unified",
            "data_types": ["code", "conversation", "text"],
            "data_ratios": {"code": 0.4, "conversation": 0.4, "text": 0.2},
            "max_length": 1024,
            "tokenizer": "gpt2",
            "cache_dir": "./data/unified_cache",
            "num_workers": 4,
        },
        "training": {
            "batch_size": 32,
            "learning_rate": 3e-4,
            "warmup_steps": 5000,
            "max_steps": 100000,
            "gradient_accumulation_steps": 4,
            "fp16": True,
            "gradient_checkpointing": True,
            "save_every": 5000,
            "eval_every": 1000,
            "log_every": 100,
            "lr_scheduler": "cosine",
            "lr_min": 1e-5,
        },
        "distributed": {
            "num_workers": 2,
            "use_gpu": True,
            "resources_per_worker": {
                "CPU": 4,
                "GPU": 1,
            },
        },
        "logging": {
            "mlflow": {
                "tracking_uri": "http://<gpu-host>:30500",
                "experiment_name": "sedd_unified_training",
            },
            "tensorboard": True,
            "log_dir": "./logs/unified",
        },
        "checkpoint": {
            "save_dir": "./checkpoints/sedd_unified",
            "keep_last_n": 5,
        },
    }


def train_loop_per_worker(config):
    """Training loop for each Ray worker"""
    import mlflow
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

    from src.data.unified_dataset import UnifiedSEDDDataset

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
    tokenizer = GPT2TokenizerFast.from_pretrained(config["dataset"]["tokenizer"])
    tokenizer.pad_token = tokenizer.eos_token

    # Create dataset
    logger.info(f"Worker {rank}: Loading unified dataset...")

    # Try to load from saved file first
    dataset_path = Path("data/unified_sedd_dataset.json")
    if dataset_path.exists():
        dataset = UnifiedSEDDDataset.load_from_file(dataset_path, tokenizer)
        logger.info(f"Loaded dataset from {dataset_path}")
    else:
        dataset = UnifiedSEDDDataset(
            tokenizer=tokenizer,
            max_length=config["dataset"]["max_length"],
            data_types=config["dataset"]["data_types"],
            data_ratios=config["dataset"]["data_ratios"],
            split="train",
        )

    # Log dataset statistics
    stats = dataset.get_data_statistics()
    logger.info(f"Dataset stats: {stats}")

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
    total_steps = config["training"]["max_steps"]
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=config["training"]["lr_min"],
    )

    # Mixed precision
    scaler = (
        torch.cuda.amp.GradScaler()
        if config["training"]["fp16"] and torch.cuda.is_available()
        else None
    )

    # MLflow tracking
    if rank == 0 and config["logging"]["mlflow"]["tracking_uri"]:
        try:
            mlflow.set_tracking_uri(config["logging"]["mlflow"]["tracking_uri"])
            mlflow.set_experiment(config["logging"]["mlflow"]["experiment_name"])
            mlflow.start_run(run_name=config["experiment"]["name"])

            # Log parameters
            mlflow.log_params(
                {
                    "model_type": config["model"]["type"],
                    "total_params": sum(p.numel() for p in score_network.parameters()),
                    "batch_size": config["training"]["batch_size"],
                    "learning_rate": config["training"]["learning_rate"],
                    "max_steps": config["training"]["max_steps"],
                    "data_types": ",".join(config["dataset"]["data_types"]),
                }
            )

            # Log dataset statistics
            for key, value in stats.items():
                mlflow.log_param(f"dataset_{key}", value)

        except Exception as e:
            logger.warning(f"MLflow logging failed: {e}")

    # Training loop
    global_step = 0
    epoch = 0

    logger.info(f"Worker {rank}: Starting training...")

    while global_step < config["training"]["max_steps"]:
        epoch += 1
        train_sampler.set_epoch(epoch)

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            data_types = batch["data_type"]  # For logging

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
                    scores.reshape(-1, config["model"]["vocab_size"]),
                    input_ids.reshape(-1),
                    reduction="none",
                )

                # Apply attention mask
                loss = loss.reshape(batch_size, -1)
                loss = (loss * attention_mask).sum() / attention_mask.sum()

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
                if global_step % config["training"]["log_every"] == 0:
                    metrics = {
                        "loss": loss.item(),
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "epoch": epoch,
                        "global_step": global_step,
                    }

                    # Count data types in batch
                    for dt in ["code", "conversation", "text"]:
                        count = sum(1 for d in data_types if d == dt)
                        metrics[f"batch_{dt}_count"] = count

                    # Report to Ray
                    train.report(metrics)

                    # Log to MLflow
                    if rank == 0 and config["logging"]["mlflow"]["tracking_uri"]:
                        try:
                            mlflow.log_metrics(metrics, step=global_step)
                        except:
                            pass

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
                        "config": config,
                    }

                    checkpoint = Checkpoint.from_dict(checkpoint_data)
                    train.report(metrics, checkpoint=checkpoint)
                    logger.info(f"Checkpoint saved at step {global_step}")

                # Check if done
                if global_step >= config["training"]["max_steps"]:
                    logger.info(f"Worker {rank}: Training complete!")
                    return

        logger.info(f"Worker {rank}: Epoch {epoch} complete")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ray-address", type=str, default="ray://<gpu-host>:30001")
    parser.add_argument("--mlflow-uri", type=str, default="http://<gpu-host>:30500")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--use-gpu", action="store_true", default=True)
    args = parser.parse_args()

    # Create config
    config = create_training_config()

    # Update with command line args
    config["logging"]["mlflow"]["tracking_uri"] = args.mlflow_uri
    config["distributed"]["num_workers"] = args.num_workers
    config["distributed"]["use_gpu"] = args.use_gpu

    logger.info("🚀 Starting Unified SEDD Training")
    logger.info(f"📊 Experiment: {config['experiment']['name']}")
    logger.info(
        f"🔧 Model: {config['model']['type']} ({config['model']['hidden_size']}d, {config['model']['num_layers']}L)"
    )
    logger.info(
        f"📚 Dataset: {config['dataset']['data_types']} with ratios {config['dataset']['data_ratios']}"
    )
    logger.info(f"🎯 Training for {config['training']['max_steps']} steps")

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

    # Create directories
    os.makedirs(config["checkpoint"]["save_dir"], exist_ok=True)
    os.makedirs(config["logging"]["log_dir"], exist_ok=True)

    # Save config
    config_path = Path(config["logging"]["log_dir"]) / "training_config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f, indent=2)
    logger.info(f"Config saved to {config_path}")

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
            checkpoint_config=train.CheckpointConfig(
                num_to_keep=config["checkpoint"]["keep_last_n"],
            ),
        ),
    )

    # Start training
    logger.info("🎯 Starting distributed training...")
    result = trainer.fit()

    logger.info(f"✅ Training complete! Final metrics: {result.metrics}")

    # Cleanup
    ray.shutdown()


if __name__ == "__main__":
    main()
