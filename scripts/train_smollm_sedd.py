#!/usr/bin/env python3
"""
SmolLM-SEDD Training Script
Day 5-7: Full training loop with MLflow tracking and real data
"""

import argparse
import json
import logging
import os

# Setup paths
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.append("/home/user/development/diffusion_model")
from models.smollm_sedd_advanced import AdvancedSmolLMSEDD, ByteDancePMAConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class TrainingConfig:
    """Training configuration with sensible defaults"""

    # Model
    model_name: str = "HuggingFaceTB/SmolLM2-135M"
    cache_dir: str = "/fast/huggingface"

    # Data
    dataset_name: str = "wikitext"
    dataset_config: str = "wikitext-103-raw-v1"
    max_seq_length: int = 256
    num_workers: int = 4

    # Training
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 4e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_steps: int = 1000
    eval_frequency: int = 50
    save_frequency: int = 100

    # Optimization
    mixed_precision: bool = True
    gradient_clip: float = 1.0

    # MLflow
    experiment_name: str = "smollm-sedd-training"
    run_name: str = f"smollm_sedd_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Checkpointing
    checkpoint_dir: str = "/fast/checkpoints/smollm-sedd"
    resume_from: Optional[str] = None

    # Early stopping
    early_stop_patience: int = 10
    early_stop_threshold: float = 0.01


class SmolLMSEDDTrainer:
    """Main trainer class for SmolLM-SEDD"""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Setup directories
        Path(self.config.checkpoint_dir).mkdir(parents=True, exist_ok=True)

        # Initialize model
        self.model = self._create_model()
        self.tokenizer = self.model.tokenizer

        # Initialize optimizer and scheduler
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()

        # Mixed precision
        self.scaler = GradScaler() if self.config.mixed_precision else None

        # Initialize data loaders
        self.train_loader = self._create_dataloader("train")
        self.val_loader = self._create_dataloader("validation")

        # Tracking
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.checkpoint_history = []

        # MLflow setup
        self._setup_mlflow()

    def _create_model(self) -> AdvancedSmolLMSEDD:
        """Create and configure the model"""
        logger.info("Creating SmolLM-SEDD model...")

        pma_config = ByteDancePMAConfig()
        model = AdvancedSmolLMSEDD(
            model_name=self.config.model_name,
            cache_dir=self.config.cache_dir,
            pma_config=pma_config,
        ).to(self.device)

        # Log model info
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Model created: {total_params:,} total params, {trainable_params:,} trainable")

        return model

    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer with proper weight decay"""
        # Separate parameters for weight decay
        decay_params = []
        no_decay_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue

            if "bias" in name or "norm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optimizer_groups = [
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

        return AdamW(optimizer_groups, lr=self.config.learning_rate, betas=(0.9, 0.95), eps=1e-8)

    def _create_scheduler(self):
        """Create learning rate scheduler"""

        def lr_lambda(step):
            # Warmup
            if step < self.config.warmup_steps:
                return step / self.config.warmup_steps
            # Cosine decay
            progress = (step - self.config.warmup_steps) / (
                self.config.max_steps - self.config.warmup_steps
            )
            return max(0.1, 0.5 * (1.0 + np.cos(np.pi * progress)))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def _create_dataloader(self, split: str) -> DataLoader:
        """Create data loader for the specified split"""
        logger.info(f"Loading {split} dataset...")

        # Load dataset
        dataset = load_dataset(
            self.config.dataset_name,
            self.config.dataset_config,
            split=split,
            cache_dir=self.config.cache_dir,
        )

        # Tokenize and prepare
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                padding="max_length",
                max_length=self.config.max_seq_length,
                return_tensors="pt",
            )

        # Process in batches
        tokenized = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names,
            desc=f"Tokenizing {split}",
        )

        # Set format for PyTorch
        tokenized.set_format(type="torch", columns=["input_ids", "attention_mask"])

        # Create DataLoader
        return DataLoader(
            tokenized,
            batch_size=self.config.batch_size,
            shuffle=(split == "train"),
            num_workers=self.config.num_workers,
            pin_memory=True,
        )

    def _setup_mlflow(self):
        """Setup MLflow tracking"""
        mlflow.set_tracking_uri("http://<gpu-host>:30500")
        mlflow.set_experiment(self.config.experiment_name)

        # Start run
        self.mlflow_run = mlflow.start_run(run_name=self.config.run_name)

        # Log configuration
        mlflow.log_params(
            {
                "model_name": self.config.model_name,
                "batch_size": self.config.batch_size,
                "learning_rate": self.config.learning_rate,
                "max_steps": self.config.max_steps,
                "max_seq_length": self.config.max_seq_length,
                "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
                "mixed_precision": self.config.mixed_precision,
                "device": str(self.device),
                "pma_merge_frequency": self.model.pma_config.merge_frequency,
                "pma_strategy": self.model.pma_config.merge_strategy,
            }
        )

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Tuple[float, Dict]:
        """Single training step"""
        self.model.train()

        # Move batch to device
        input_ids = batch["input_ids"].to(self.device)

        # Mixed precision training
        with autocast(enabled=self.config.mixed_precision):
            loss, metrics = self.model.compute_loss(input_ids, return_metrics=True)
            loss = loss / self.config.gradient_accumulation_steps

        # Backward pass
        if self.config.mixed_precision:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        # Gradient accumulation
        if (self.global_step + 1) % self.config.gradient_accumulation_steps == 0:
            # Gradient clipping
            if self.config.mixed_precision:
                self.scaler.unscale_(self.optimizer)

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)

            # Optimizer step
            if self.config.mixed_precision:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

            self.scheduler.step()
            self.optimizer.zero_grad()

        return loss.item() * self.config.gradient_accumulation_steps, metrics

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Evaluate on validation set"""
        self.model.eval()

        total_loss = 0
        total_steps = 0

        for batch in tqdm(self.val_loader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(self.device)

            with autocast(enabled=self.config.mixed_precision):
                loss, _ = self.model.compute_loss(input_ids, return_metrics=True)

            total_loss += loss.item()
            total_steps += 1

        avg_loss = total_loss / total_steps
        perplexity = np.exp(min(avg_loss, 10))  # Cap to prevent overflow

        return {"val_loss": avg_loss, "val_perplexity": perplexity}

    def save_checkpoint(self, metrics: Dict[str, float]):
        """Save model checkpoint"""
        checkpoint_path = (
            Path(self.config.checkpoint_dir) / f"checkpoint_step_{self.global_step}.pt"
        )

        checkpoint = {
            "model_state_dict": self.model.diffusion_head.state_dict(),  # Only save trainable parts
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "metrics": metrics,
            "config": self.config.__dict__,
        }

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint to {checkpoint_path}")

        # Track for PMA
        self.checkpoint_history.append(
            {"path": str(checkpoint_path), "step": self.global_step, "metrics": metrics}
        )

        # MLflow artifact
        mlflow.log_artifact(str(checkpoint_path))

        return checkpoint_path

    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        logger.info(f"Loading checkpoint from {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.diffusion_head.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.global_step = checkpoint["global_step"]

        logger.info(f"Resumed from step {self.global_step}")

    def perform_pma_merge(self):
        """Perform ByteDance PMA checkpoint merging"""
        if len(self.checkpoint_history) < 2:
            return

        logger.info(f"🔄 Performing PMA merge at step {self.global_step}")

        # Load recent checkpoints
        checkpoints_to_merge = []
        for checkpoint_info in self.checkpoint_history[-3:]:  # Last 3 checkpoints
            checkpoint = torch.load(checkpoint_info["path"], map_location=self.device)
            checkpoints_to_merge.append(checkpoint["model_state_dict"])

        # Perform merge
        self.model.merge_checkpoints(checkpoints_to_merge)

        # Log to MLflow
        mlflow.log_metric("pma_merge_performed", 1, step=self.global_step)
        logger.info("✅ PMA merge complete")

    def train(self):
        """Main training loop"""
        logger.info("Starting training...")

        # Training metrics
        train_losses = []
        early_stop_counter = 0

        # Progress bar
        pbar = tqdm(total=self.config.max_steps, desc="Training")

        try:
            while self.global_step < self.config.max_steps:
                for batch in self.train_loader:
                    # Training step
                    loss, metrics = self.train_step(batch)
                    train_losses.append(loss)

                    # Update progress
                    self.global_step += 1
                    pbar.update(1)

                    # Log metrics
                    if self.global_step % 10 == 0:
                        avg_loss = np.mean(train_losses[-10:])
                        mlflow.log_metrics(
                            {
                                "train_loss": avg_loss,
                                "train_perplexity": metrics.get("perplexity", 0),
                                "learning_rate": self.scheduler.get_last_lr()[0],
                                "gpu_memory_allocated": torch.cuda.memory_allocated() / 1e9
                                if torch.cuda.is_available()
                                else 0,
                            },
                            step=self.global_step,
                        )

                        pbar.set_postfix(
                            {
                                "loss": f"{avg_loss:.4f}",
                                "ppl": f"{metrics.get('perplexity', 0):.2f}",
                                "lr": f"{self.scheduler.get_last_lr()[0]:.2e}",
                            }
                        )

                    # Evaluation
                    if self.global_step % self.config.eval_frequency == 0:
                        val_metrics = self.evaluate()

                        # Log validation metrics
                        mlflow.log_metrics(
                            {
                                "val_loss": val_metrics["val_loss"],
                                "val_perplexity": val_metrics["val_perplexity"],
                            },
                            step=self.global_step,
                        )

                        logger.info(
                            f"Step {self.global_step}: "
                            f"Val Loss: {val_metrics['val_loss']:.4f}, "
                            f"Val PPL: {val_metrics['val_perplexity']:.2f}"
                        )

                        # Early stopping check
                        if (
                            val_metrics["val_loss"]
                            < self.best_val_loss - self.config.early_stop_threshold
                        ):
                            self.best_val_loss = val_metrics["val_loss"]
                            early_stop_counter = 0
                        else:
                            early_stop_counter += 1

                        if early_stop_counter >= self.config.early_stop_patience:
                            logger.warning("🛑 Early stopping triggered!")
                            mlflow.log_metric("early_stop_triggered", 1, step=self.global_step)
                            break

                    # Save checkpoint
                    if self.global_step % self.config.save_frequency == 0:
                        checkpoint_metrics = {
                            "train_loss": np.mean(train_losses[-100:]),
                            "val_loss": val_metrics.get("val_loss", float("inf")),
                        }
                        self.save_checkpoint(checkpoint_metrics)

                    # PMA merge
                    if self.model.should_merge_checkpoints():
                        self.perform_pma_merge()

                    # Update training phase
                    self.model.update_phase()

                    # Check if we've reached max steps
                    if self.global_step >= self.config.max_steps:
                        break

                # Check early stopping
                if early_stop_counter >= self.config.early_stop_patience:
                    break

        except KeyboardInterrupt:
            logger.info("Training interrupted by user")

        finally:
            # Final evaluation
            final_metrics = self.evaluate()
            logger.info(f"Final validation metrics: {final_metrics}")

            # Save final checkpoint
            self.save_checkpoint(final_metrics)

            # Log final metrics
            mlflow.log_metrics(
                {
                    "final_val_loss": final_metrics["val_loss"],
                    "final_val_perplexity": final_metrics["val_perplexity"],
                    "total_steps": self.global_step,
                }
            )

            # End MLflow run
            mlflow.end_run()

            pbar.close()
            logger.info("Training complete!")


def main():
    parser = argparse.ArgumentParser(description="Train SmolLM-SEDD model")
    parser.add_argument("--config", type=str, help="Path to config JSON file")
    parser.add_argument("--batch-size", type=int, help="Batch size")
    parser.add_argument("--learning-rate", type=float, help="Learning rate")
    parser.add_argument("--max-steps", type=int, help="Maximum training steps")
    parser.add_argument("--mixed-precision", action="store_true", help="Use mixed precision")
    parser.add_argument("--resume", type=str, help="Resume from checkpoint")
    args = parser.parse_args()

    # Load config
    config = TrainingConfig()

    # Override from JSON if provided
    if args.config:
        with open(args.config, "r") as f:
            config_dict = json.load(f)
            for key, value in config_dict.items():
                setattr(config, key, value)

    # Override from command line
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.learning_rate:
        config.learning_rate = args.learning_rate
    if args.max_steps:
        config.max_steps = args.max_steps
    if args.mixed_precision:
        config.mixed_precision = True
    if args.resume:
        config.resume_from = args.resume

    # Create trainer and start training
    trainer = SmolLMSEDDTrainer(config)

    # Resume if checkpoint provided
    if config.resume_from:
        trainer.load_checkpoint(config.resume_from)

    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
