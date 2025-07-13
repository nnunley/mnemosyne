#!/usr/bin/env python3
"""
Mnemosyne Training Script

Main training loop for the Memory-Enhanced Diffusion Language Model.
Handles distributed training via Ray and experiment tracking with MLflow.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.mnemosyne_config_networked import create_titans_config
from src.data import create_dataloaders
from src.models.mnemosyne_model import (
    MnemosyneConfig,
    MnemosyneWithDiffusion,
    get_mnemosyne_base,
    get_mnemosyne_large,
    get_mnemosyne_small,
)


def setup_logging():
    """Set up MLflow and logging."""
    import mlflow

    # Get MLflow URI from network config
    from src.config.network_config import get_network_manager

    nm = get_network_manager()
    mlflow_uri = nm.get_mlflow_uri()

    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("mnemosyne-diffusion")

    return mlflow


def create_model(config: Dict) -> nn.Module:
    """Create the Mnemosyne model."""
    # Select model size
    model_size = config.get("model_size", "base")

    if model_size == "small":
        model_config = get_mnemosyne_small()
    elif model_size == "base":
        model_config = get_mnemosyne_base()
    elif model_size == "large":
        model_config = get_mnemosyne_large()
    else:
        # Custom configuration
        model_config = MnemosyneConfig(
            vocab_size=config.get("vocab_size", 50257),
            d_model=config.get("d_model", 768),
            n_heads=config.get("n_heads", 12),
            n_layers=config.get("n_layers", 12),
            d_ff=config.get("d_ff", 3072),
            max_seq_len=config.get("max_seq_len", 2048),
        )

    # Create model with diffusion
    model = MnemosyneWithDiffusion(model_config)

    return model


def train_step(
    model: MnemosyneWithDiffusion,
    batch: Dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_diffusion: bool = True,
) -> Dict[str, float]:
    """Single training step."""
    model.train()

    # Move batch to device
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    labels = batch.get("labels", input_ids).to(device)

    batch_size = input_ids.shape[0]

    if use_diffusion:
        # Sample random timesteps for diffusion training
        timesteps = torch.randint(
            0, model.config.diffusion_config.max_timesteps, (batch_size,), device=device
        )

        # Apply forward diffusion
        x_t = model.diffusion.q_sample(input_ids, timesteps)

        # Cache x_t for the model to use
        model._x_t_cached = x_t

        # Forward pass with diffusion
        outputs = model(
            input_ids=x_t, timesteps=timesteps, labels=labels, attention_mask=attention_mask
        )

        # Clear cache
        if hasattr(model, "_x_t_cached"):
            delattr(model, "_x_t_cached")
    else:
        # Standard language modeling
        outputs = model(input_ids=input_ids, labels=labels, attention_mask=attention_mask)

    loss = outputs["loss"]

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    # Return metrics
    metrics = {"loss": loss.item()}
    if "score_entropy_loss" in outputs:
        metrics["score_entropy_loss"] = outputs["score_entropy_loss"].item()
    if "elbo_loss" in outputs:
        metrics["elbo_loss"] = outputs["elbo_loss"].item()

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train Mnemosyne model")
    parser.add_argument("--config", type=str, default="configs/mnemosyne_base.yaml")
    parser.add_argument("--train-data", type=str, nargs="+", help="Training data files")
    parser.add_argument("--val-data", type=str, nargs="+", help="Validation data files")
    parser.add_argument(
        "--model-size", type=str, default="small", choices=["small", "base", "large", "custom"]
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/mnemosyne")
    parser.add_argument("--use-ray", action="store_true", help="Use Ray for distributed training")
    parser.add_argument(
        "--use-diffusion", action="store_true", default=True, help="Use diffusion training"
    )
    parser.add_argument("--warmup-steps", type=int, default=1000, help="Number of warmup steps")

    args = parser.parse_args()

    print("🌊 Starting Mnemosyne Training")
    print("=" * 50)

    # Load configuration
    if Path(args.config).exists():
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
    else:
        print(f"Config file {args.config} not found, using defaults")
        config = {}

    # Override config with command line args
    config["model_size"] = args.model_size
    config["max_seq_len"] = args.max_length

    # Setup MLflow
    mlflow = setup_logging()

    # Create model
    device = torch.device(args.device)
    model = create_model(config).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Model size: {args.model_size}")
    print(f"Device: {device}")
    print(f"Diffusion training: {args.use_diffusion}")
    print(f"Loss type: {model.config.diffusion_config.loss_type}")

    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.1
    )

    # Create data loaders
    if args.train_data:
        # Use provided data files
        dataloaders = create_dataloaders(
            train_paths=args.train_data,
            val_paths=args.val_data,
            tokenizer_name="gpt2",
            batch_size=args.batch_size,
            max_length=args.max_length,
            num_workers=4,
            shuffle=True,
        )
        train_dataloader = dataloaders["train"]
        val_dataloader = dataloaders.get("val", None)
    else:
        # Create dummy data for testing
        print("No training data provided, using dummy data for testing")
        from torch.utils.data import DataLoader, TensorDataset

        dummy_data = torch.randint(0, model.config.vocab_size, (1000, args.max_length))
        dataset = TensorDataset(dummy_data)

        from src.data import DiffusionDataCollator

        collator = DiffusionDataCollator(
            pad_token_id=50256, max_length=args.max_length  # GPT-2 EOS token
        )

        train_dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=lambda x: collator([{"input_ids": t[0], "length": len(t[0])} for t in x]),
        )
        val_dataloader = None

    # Training loop
    print("\n🚀 Beginning training...")

    with mlflow.start_run():
        # Log parameters
        mlflow.log_params(
            {
                "model_type": "mnemosyne_v1",
                "model_size": args.model_size,
                "vocab_size": model.config.vocab_size,
                "d_model": model.config.d_model,
                "n_layers": model.config.n_layers,
                "learning_rate": args.learning_rate,
                "batch_size": args.batch_size,
                "max_length": args.max_length,
                "use_diffusion": args.use_diffusion,
                "diffusion_schedule": model.config.diffusion_config.schedule_type,
                "loss_type": model.config.diffusion_config.loss_type,
            }
        )

        global_step = 0
        best_val_loss = float("inf")

        # Learning rate scheduler
        from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=args.warmup_steps, T_mult=2)

        for epoch in range(args.epochs):
            epoch_losses = []
            epoch_start = time.time()

            # Training loop
            model.train()
            for batch_idx, batch in enumerate(train_dataloader):
                metrics = train_step(
                    model, batch, optimizer, device, use_diffusion=args.use_diffusion
                )

                epoch_losses.append(metrics["loss"])
                global_step += 1

                # Update learning rate
                scheduler.step()

                # Log metrics periodically
                if global_step % 10 == 0:
                    metrics["learning_rate"] = scheduler.get_last_lr()[0]
                    mlflow.log_metrics(metrics, step=global_step)

                if batch_idx % 50 == 0:
                    print(
                        f"Epoch {epoch+1}/{args.epochs} | Batch {batch_idx}/{len(train_dataloader)} | "
                        f"Loss: {metrics['loss']:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}"
                    )

            # Validation loop
            if val_dataloader:
                model.eval()
                val_losses = []
                with torch.no_grad():
                    for batch in val_dataloader:
                        input_ids = batch["input_ids"].to(device)
                        attention_mask = batch.get("attention_mask", None)
                        if attention_mask is not None:
                            attention_mask = attention_mask.to(device)
                        labels = batch.get("labels", input_ids).to(device)

                        if args.use_diffusion:
                            # Sample timesteps for validation
                            batch_size = input_ids.shape[0]
                            timesteps = torch.randint(
                                0,
                                model.config.diffusion_config.max_timesteps,
                                (batch_size,),
                                device=device,
                            )
                            x_t = model.diffusion.q_sample(input_ids, timesteps)
                            model._x_t_cached = x_t
                            outputs = model(
                                x_t,
                                timesteps=timesteps,
                                labels=labels,
                                attention_mask=attention_mask,
                            )
                            if hasattr(model, "_x_t_cached"):
                                delattr(model, "_x_t_cached")
                        else:
                            outputs = model(input_ids, labels=labels, attention_mask=attention_mask)

                        val_losses.append(outputs["loss"].item())

                avg_val_loss = sum(val_losses) / len(val_losses)
                print(f"Validation Loss: {avg_val_loss:.4f}")
                mlflow.log_metric("val_loss", avg_val_loss, step=global_step)

                # Save best model
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    best_checkpoint_path = Path(args.checkpoint_dir) / "mnemosyne_best.pt"
                    best_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "epoch": epoch + 1,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict(),
                            "best_val_loss": best_val_loss,
                            "config": model.config,
                        },
                        best_checkpoint_path,
                    )
                    print(f"💾 Saved best model with val loss: {best_val_loss:.4f}")

            # Epoch summary
            epoch_time = time.time() - epoch_start
            avg_loss = sum(epoch_losses) / len(epoch_losses)

            print(f"Epoch {epoch+1} complete | Time: {epoch_time:.1f}s | Avg Loss: {avg_loss:.4f}")

            mlflow.log_metrics({"epoch_loss": avg_loss, "epoch_time": epoch_time}, step=global_step)

            # Save checkpoint
            if (epoch + 1) % 5 == 0:
                checkpoint_path = Path(args.checkpoint_dir) / f"mnemosyne_epoch_{epoch+1}.pt"
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "config": model.config,
                        "args": vars(args),
                    },
                    checkpoint_path,
                )

                print(f"💾 Saved checkpoint: {checkpoint_path}")

    print("\n✅ Training complete!")
    print("=" * 50)
    print("Next steps:")
    print("1. Evaluate with: python scripts/evaluate_mnemosyne.py")
    print("2. Generate with: python scripts/generate.py --model mnemosyne")
    print("3. Add memory system for Phase 2")


if __name__ == "__main__":
    main()
