#!/usr/bin/env python3
"""
Distributed training script for SEDD model using Ray.
Supports SmolLM3-style multi-stage training with S3 data loading.
"""

import argparse
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import ray
import torch
import torch.nn as nn
from ray import train
from ray.air.integrations.wandb import WandbLoggerCallback
from ray.train import CheckpointConfig, RunConfig, ScalingConfig
from ray.train.torch import TorchTrainer
from torch.utils.data import DataLoader

from infrastructure.config import Config
from src.data.s3_dataset import S3TextDataset
from src.model.config import SEDDConfig
from src.model.sedd_model import SEDDModel
from src.training.trainer import SEDDTrainer

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_model_config(stage: int) -> SEDDConfig:
    """Create model configuration based on training stage."""
    # Base configuration
    base_config = {
        "vocab_size": 50257,  # GPT-2 tokenizer
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "hidden_dropout_prob": 0.1,
        "attention_probs_dropout_prob": 0.1,
        "max_position_embeddings": 2048,
        "layer_norm_eps": 1e-12,
        "pad_token_id": 50256,
        "position_embedding_type": "absolute",
        "use_cache": False,
        "classifier_dropout": 0.1,
    }

    # Stage-specific adjustments
    if stage == 1:
        # Stage 1: Warm-up with code data
        base_config.update(
            {
                "max_position_embeddings": 2048,
                "learning_rate": 5e-4,
                "warmup_steps": 2000,
            }
        )
    elif stage == 2:
        # Stage 2: Main training
        base_config.update(
            {
                "max_position_embeddings": 2048,
                "learning_rate": 3e-4,
                "warmup_steps": 1000,
            }
        )
    elif stage == 3:
        # Stage 3: Annealing
        base_config.update(
            {
                "max_position_embeddings": 2048,
                "learning_rate": 1e-4,
                "warmup_steps": 0,
            }
        )

    return SEDDConfig(**base_config)


def get_stage_data_config(stage: int) -> Dict[str, Any]:
    """Get data configuration for each training stage."""
    stage_configs = {
        1: {
            "datasets": {
                "stack-dedup": 0.4,
                "bigcode-python": 0.3,
                "bigcode-other": 0.3,
            },
            "num_tokens": 100_000_000_000,  # 100B tokens
            "batch_size": 256,
            "sequence_length": 2048,
        },
        2: {
            "datasets": {
                "fineweb-edu-dedup": 0.55,
                "dclm-baseline": 0.20,
                "stack-dedup": 0.10,
                "bigcode-python": 0.075,
                "bigcode-other": 0.075,
            },
            "num_tokens": 11_000_000_000_000,  # 11T tokens
            "batch_size": 512,
            "sequence_length": 2048,
        },
        3: {
            "datasets": {
                "dclm-baseline": 0.60,
                "bigcode-python": 0.20,
                "bigcode-other": 0.20,
            },
            "num_tokens": 100_000_000_000,  # 100B tokens
            "batch_size": 256,
            "sequence_length": 2048,
        },
    }
    return stage_configs.get(stage, stage_configs[1])


def train_func(config: Dict[str, Any]):
    """Training function to run on each worker."""
    import boto3
    from torch.nn.parallel import DistributedDataParallel as DDP

    # Initialize process group
    torch.distributed.init_process_group(backend="nccl")

    # Get local rank and device
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    # Create model
    model_config = create_model_config(config["stage"])
    model = SEDDModel(model_config)
    model = model.to(device)
    model = DDP(model, device_ids=[local_rank])

    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )

    # Create data loader with S3 backend
    s3_client = boto3.client(
        "s3",
        endpoint_url=config["s3_endpoint"],
        aws_access_key_id=config["s3_access_key"],
        aws_secret_access_key=config["s3_secret_key"],
    )

    dataset = S3TextDataset(
        s3_client=s3_client,
        bucket_name=config["s3_bucket"],
        prefix=f"stage{config['stage']}/",
        sequence_length=config["sequence_length"],
        tokenizer_name="gpt2",
    )

    data_loader = DataLoader(
        dataset,
        batch_size=config["batch_size_per_worker"],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    # Training loop
    global_step = 0
    for epoch in range(config["num_epochs"]):
        model.train()

        for batch_idx, batch in enumerate(data_loader):
            # Move batch to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
            )

            loss = outputs.loss

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Logging
            if global_step % 100 == 0:
                train.report(
                    {
                        "loss": loss.item(),
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "epoch": epoch,
                        "global_step": global_step,
                    }
                )

            global_step += 1

            # Checkpoint
            if global_step % 5000 == 0:
                checkpoint = {
                    "model_state_dict": model.module.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "global_step": global_step,
                    "epoch": epoch,
                }
                train.report({"checkpoint": checkpoint})

    # Final checkpoint
    final_checkpoint = {
        "model_state_dict": model.module.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "global_step": global_step,
        "epoch": config["num_epochs"],
    }
    train.report({"final_checkpoint": final_checkpoint})


def main():
    parser = argparse.ArgumentParser(description="Distributed SEDD Training")
    parser.add_argument(
        "--stage",
        type=int,
        default=1,
        choices=[1, 2, 3],
        help="Training stage (1: warm-up, 2: main, 3: annealing)",
    )
    parser.add_argument("--num-workers", type=int, default=2, help="Number of distributed workers")
    parser.add_argument("--use-gpu", action="store_true", default=True, help="Use GPU for training")
    parser.add_argument(
        "--checkpoint-dir", type=str, default="./checkpoints", help="Directory to save checkpoints"
    )
    parser.add_argument(
        "--experiment-name", type=str, default=None, help="Experiment name for tracking"
    )
    parser.add_argument("--resume-from", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument(
        "--wandb-project", type=str, default="sedd-training", help="Weights & Biases project name"
    )
    parser.add_argument(
        "--ray-address", type=str, default="<gpu-host>:10001", help="Ray cluster address"
    )

    args = parser.parse_args()

    # Initialize Ray
    logger.info(f"Connecting to Ray cluster at {args.ray_address}")
    ray.init(address=args.ray_address)

    # Check available resources
    resources = ray.available_resources()
    logger.info(
        f"Available resources: CPUs={resources.get('CPU', 0)}, "
        f"GPUs={resources.get('GPU', 0)}, "
        f"Memory={resources.get('memory', 0) / 1e9:.1f}GB"
    )

    # Load configuration
    config = Config()
    stage_config = get_stage_data_config(args.stage)

    # Calculate batch size per worker
    total_batch_size = stage_config["batch_size"]
    batch_size_per_worker = total_batch_size // args.num_workers

    # Training configuration
    train_config = {
        "stage": args.stage,
        "learning_rate": 3e-4,
        "batch_size_per_worker": batch_size_per_worker,
        "sequence_length": stage_config["sequence_length"],
        "num_epochs": 1,  # Adjust based on token count
        "s3_endpoint": config.s3_endpoint_url,
        "s3_access_key": config.s3_access_key_id,
        "s3_secret_key": config.s3_secret_access_key,
        "s3_bucket": config.s3_bucket_datasets,
    }

    # Create experiment name
    if args.experiment_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.experiment_name = f"sedd_stage{args.stage}_{timestamp}"

    # Set up callbacks
    callbacks = []
    if args.wandb_project:
        callbacks.append(
            WandbLoggerCallback(
                project=args.wandb_project,
                name=args.experiment_name,
                config=train_config,
            )
        )

    # Create trainer
    trainer = TorchTrainer(
        train_func,
        train_loop_config=train_config,
        scaling_config=ScalingConfig(
            num_workers=args.num_workers,
            use_gpu=args.use_gpu,
            resources_per_worker={
                "GPU": 1 if args.use_gpu else 0,
                "CPU": 4,
            },
        ),
        run_config=RunConfig(
            name=args.experiment_name,
            checkpoint_config=CheckpointConfig(
                num_to_keep=3,
                checkpoint_frequency=5,
                checkpoint_at_end=True,
            ),
            callbacks=callbacks,
            storage_path=args.checkpoint_dir,
        ),
    )

    # Resume from checkpoint if specified
    if args.resume_from:
        logger.info(f"Resuming from checkpoint: {args.resume_from}")
        trainer = trainer.restore(args.resume_from)

    # Start training
    logger.info(f"Starting training stage {args.stage} with {args.num_workers} workers")
    logger.info(
        f"Total batch size: {total_batch_size}, " f"Per-worker batch size: {batch_size_per_worker}"
    )
    logger.info(f"Target tokens: {stage_config['num_tokens']:,}")

    result = trainer.fit()

    logger.info(f"Training completed! Best checkpoint: {result.checkpoint}")

    # Save final model to S3
    if result.checkpoint:
        logger.info("Uploading final model to S3...")
        # TODO: Implement S3 upload

    ray.shutdown()


if __name__ == "__main__":
    main()
