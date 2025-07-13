#!/usr/bin/env python3
"""
Distributed training script for Mnemosyne using Ray Datasets.
Loads real training data from SeaweedFS instead of dummy data.
"""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pyarrow.fs as pa_fs
import pyarrow.parquet as pq
import ray
import ray.data
import torch
from ray import train
from ray.train import ScalingConfig
from ray.train.torch import TorchTrainer

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Load environment variables
from dotenv import load_dotenv
from transformers import AutoTokenizer

from src.config.hyperparameters import (
    get_efficiency_hyperparams,
    get_full_hyperparams,
    get_neurosymbolic_hyperparams,
)
from src.models.mnemosyne_model import MnemosyneWithDiffusion
from src.tracking.mlflow_enhanced import MnemosyneMLflowTracker

load_dotenv(".env.cluster")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocessor for tokenizing text data."""

    def __init__(self, tokenizer_name: str = "gpt2", max_length: int = 512):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_length = max_length

    def __call__(self, batch: Dict[str, any]) -> Dict[str, any]:
        """Tokenize a batch of text."""
        # Extract text from different dataset formats
        if "text" in batch:
            texts = batch["text"]
        elif "content" in batch:
            texts = batch["content"]
        elif "code" in batch:
            texts = batch["code"]
        else:
            # Try to find the first string column
            for key, value in batch.items():
                if isinstance(value[0], str):
                    texts = value
                    break
            else:
                raise ValueError(f"No text column found in batch: {batch.keys()}")

        # Tokenize
        encoded = self.tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="np",
        )

        # Create output batch
        output = {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": encoded["input_ids"],  # For language modeling
        }

        return output


def load_datasets_from_s3(
    s3_endpoint: str,
    bucket: str = "mnemosyne-data",
    datasets: Optional[list] = None,
    max_samples_per_dataset: int = 100000,
) -> ray.data.Dataset:
    """Load datasets from SeaweedFS S3 storage."""

    # Default datasets if not specified
    if datasets is None:
        datasets = [
            "fineweb-edu",
            "the-stack-v2-python",
            "open-web-math",
            "wikipedia",
            "starcoder-python",
            "arxiv",
        ]

    # S3 filesystem
    fs = pa_fs.S3FileSystem(
        endpoint_override=s3_endpoint, access_key="admin", secret_key="admin_secret"
    )

    all_datasets = []

    for dataset_name in datasets:
        logger.info(f"Loading {dataset_name} from S3...")

        try:
            # Read parquet files from S3
            dataset_path = f"{bucket}/{dataset_name}"
            dataset = ray.data.read_parquet(f"s3://{dataset_path}", filesystem=fs)

            # Limit samples if needed
            if max_samples_per_dataset > 0:
                dataset = dataset.limit(max_samples_per_dataset)

            all_datasets.append(dataset)
            logger.info(f"✅ Loaded {dataset_name}: {dataset.count()} samples")

        except Exception as e:
            logger.warning(f"⚠️ Failed to load {dataset_name}: {e}")
            continue

    if not all_datasets:
        raise RuntimeError("No datasets could be loaded from S3!")

    # Combine all datasets
    combined_dataset = ray.data.concat(all_datasets)
    logger.info(f"📊 Total samples: {combined_dataset.count()}")

    return combined_dataset


def train_loop_per_worker(config: dict):
    """Training loop that runs on each Ray worker."""

    # Get hyperparameters
    config_name = config["config_name"]
    if config_name == "full":
        hyperparams = get_full_hyperparams()
    elif config_name == "efficiency":
        hyperparams = get_efficiency_hyperparams()
    elif config_name == "neurosymbolic":
        hyperparams = get_neurosymbolic_hyperparams()
    else:
        raise ValueError(f"Unknown config: {config_name}")

    # Update hyperparameters from config
    hyperparams.training.batch_size = config["batch_size"]
    hyperparams.training.learning_rate = config.get(
        "learning_rate", hyperparams.training.learning_rate
    )

    # Create model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MnemosyneWithDiffusion(hyperparams).to(device)

    # Use DDP if multiple GPUs
    model = train.torch.prepare_model(model)

    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=hyperparams.training.learning_rate,
        weight_decay=hyperparams.training.weight_decay,
    )

    # Setup tracking (only on rank 0)
    tracker = None
    if train.get_context().get_world_rank() == 0:
        tracker = MnemosyneMLflowTracker(
            experiment_name=config["experiment_name"], run_name=config["run_name"]
        )
        tracker.start_run(hyperparams, model)

    # Get dataset shard for this worker
    train_dataset_shard = train.get_dataset_shard("train")

    # Training loop
    step = 0
    for epoch in range(config["num_epochs"]):
        # Iterate through batches
        for batch in train_dataset_shard.iter_torch_batches(
            batch_size=config["batch_size"], local_shuffle_buffer_size=1000
        ):
            # Move batch to device
            batch = {k: v.to(device) for k, v in batch.items()}

            # Add timesteps for diffusion
            batch_size = batch["input_ids"].shape[0]
            batch["timesteps"] = torch.randint(0, 1000, (batch_size,), device=device)

            # Forward pass
            model.train()
            optimizer.zero_grad()
            outputs = model(**batch)

            # Calculate total loss
            loss = outputs["loss"]
            if "moe_load_balancing_loss" in outputs:
                loss = loss + outputs["moe_load_balancing_loss"]

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Log metrics
            if step % 10 == 0:
                metrics = {
                    "loss": loss.item(),
                    "perplexity": torch.exp(outputs["loss"]).item(),
                    "epoch": epoch,
                    "step": step,
                }

                # Add auxiliary metrics
                for key in ["moe_load_balancing_loss", "memory_utilization", "reasoning_steps"]:
                    if key in outputs:
                        metrics[key] = (
                            outputs[key].item() if torch.is_tensor(outputs[key]) else outputs[key]
                        )

                # Report to Ray Train
                train.report(metrics)

                # Log to MLflow
                if tracker:
                    tracker.log_training_metrics(metrics, step)

            step += 1

            # Early stopping for demo
            if step >= config["max_steps"]:
                break

        if step >= config["max_steps"]:
            break

    # Save final checkpoint
    if train.get_context().get_world_rank() == 0:
        checkpoint_dir = Path(config["checkpoint_dir"])
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "model_state_dict": model.module.state_dict()
                if hasattr(model, "module")
                else model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "hyperparams": hyperparams.to_dict(),
                "step": step,
            },
            checkpoint_dir / f"final_checkpoint.pt",
        )

        logger.info(f"✅ Saved checkpoint to {checkpoint_dir}")


def main():
    parser = argparse.ArgumentParser(description="Mnemosyne Training with Ray Datasets")
    parser.add_argument(
        "--config",
        default="full",
        choices=["full", "efficiency", "neurosymbolic"],
        help="Model configuration to use",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size per worker")
    parser.add_argument("--num-workers", type=int, default=2, help="Number of distributed workers")
    parser.add_argument("--use-gpu", action="store_true", help="Use GPU for training")
    parser.add_argument("--num-epochs", type=int, default=1, help="Number of epochs")
    parser.add_argument("--max-steps", type=int, default=1000, help="Maximum training steps")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["fineweb-edu", "the-stack-v2-python", "wikipedia"],
        help="Datasets to use for training",
    )
    parser.add_argument("--max-samples", type=int, default=100000, help="Max samples per dataset")
    parser.add_argument(
        "--ray-address",
        type=str,
        default=os.getenv("RAY_ADDRESS", "auto"),
        help="Ray cluster address",
    )
    parser.add_argument(
        "--s3-endpoint",
        type=str,
        default=os.getenv(
            "S3_ENDPOINT_URL", "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
        ),
        help="S3 endpoint for data",
    )

    args = parser.parse_args()

    print("🚀 Mnemosyne Training with Ray Datasets")
    print("=" * 50)
    print(f"Configuration: {args.config}")
    print(f"Batch size: {args.batch_size}")
    print(f"Workers: {args.num_workers}")
    print(f"GPUs: {args.use_gpu}")
    print(f"Datasets: {args.datasets}")
    print(f"S3 endpoint: {args.s3_endpoint}")
    print()

    # Initialize Ray
    if args.ray_address != "auto":
        ray.init(address=args.ray_address)
    else:
        ray.init()

    print(f"✅ Connected to Ray cluster")
    print(f"📊 Resources: {ray.available_resources()}")
    print()

    # Load datasets
    print("📥 Loading datasets from SeaweedFS...")
    dataset = load_datasets_from_s3(
        s3_endpoint=args.s3_endpoint,
        datasets=args.datasets,
        max_samples_per_dataset=args.max_samples,
    )

    # Preprocess dataset
    print("🔧 Preprocessing data...")
    preprocessor = DataPreprocessor(max_length=512)
    dataset = dataset.map_batches(
        preprocessor, batch_format="numpy", num_cpus=0.5  # Use fractional CPUs for preprocessing
    )

    # Split into train/val (90/10)
    train_dataset, val_dataset = dataset.train_test_split(test_size=0.1)
    print(f"📊 Train samples: {train_dataset.count()}, Val samples: {val_dataset.count()}")

    # Configure training
    train_config = {
        "config_name": args.config,
        "batch_size": args.batch_size,
        "num_epochs": args.num_epochs,
        "max_steps": args.max_steps,
        "experiment_name": f"mnemosyne_ray_data_{args.config}",
        "run_name": f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "checkpoint_dir": f"checkpoints/mnemosyne_{args.config}_ray_data",
    }

    # Create Ray Train trainer
    scaling_config = ScalingConfig(
        num_workers=args.num_workers,
        use_gpu=args.use_gpu,
        resources_per_worker={"CPU": 2, "GPU": 1 if args.use_gpu else 0},
    )

    trainer = TorchTrainer(
        train_loop_per_worker=train_loop_per_worker,
        train_loop_config=train_config,
        scaling_config=scaling_config,
        datasets={"train": train_dataset},
    )

    # Start training
    print("\n🏋️ Starting distributed training with real data...")
    result = trainer.fit()

    # Print results
    print("\n📊 Training Results:")
    print(f"Final loss: {result.metrics.get('loss', 'N/A'):.4f}")
    print(f"Final perplexity: {result.metrics.get('perplexity', 'N/A'):.2f}")
    print(f"Total steps: {result.metrics.get('step', 'N/A')}")

    print(f"\n✅ Training completed!")
    print(f"📈 View results in MLflow: http://<gpu-host>:30500")
    print(f"📁 Checkpoints saved to: {train_config['checkpoint_dir']}")

    # Cleanup
    ray.shutdown()


if __name__ == "__main__":
    main()
