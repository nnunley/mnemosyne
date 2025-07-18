#!/usr/bin/env python3
"""
SEDD Foundation Training Script (SmolLM Phase 1)

Implements the foundation phase of SmolLM-inspired training with:
- SeaweedFS checkpointing and resume capability
- Support for both from-scratch and AR adaptation approaches
- Exercism v2.0 dataset integration
- Comprehensive MLflow tracking
- Distributed training via Ray
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import mlflow
import numpy as np
import ray
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.exercism_dataset import ExercismDataset
from src.models.sedd_losses import ScoreEntropyLoss
from src.models.sedd_model import SEDDConfig, SEDDModel
from src.training.checkpoint_manager import CheckpointMetadata, SeaweedFSCheckpointManager
from src.training.sedd_mlflow_metrics import calculate_sedd_metrics, log_sedd_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ARToDiffusionAdapter(nn.Module):
    """
    Adapter to convert AR models to diffusion models.
    Based on DiffuLLaMA attention mask annealing approach.
    """

    def __init__(
        self,
        base_model: nn.Module,
        enable_shift: bool = True,
        annealing_steps: int = 100000,
    ):
        super().__init__()
        self.base_model = base_model
        self.enable_shift = enable_shift
        self.annealing_steps = annealing_steps
        self.current_step = 0

        # Disable causal mask in base model if possible
        if hasattr(base_model, "config"):
            base_model.config.is_decoder = False

    def get_annealed_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Generate annealed attention mask transitioning from causal to bidirectional."""
        # Calculate annealing progress
        p = min(1.0, self.current_step / self.annealing_steps)

        # Create causal mask
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=device))

        # Gradually add bidirectional connections
        if p > 0:
            random_mask = torch.rand(seq_len, seq_len, device=device) < p
            mask = torch.logical_or(causal_mask, random_mask).float()
        else:
            mask = causal_mask

        return mask

    def forward(self, input_ids, timesteps, attention_mask=None):
        """Forward pass with annealed attention mask."""
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Get annealed mask
        if self.training:
            annealed_mask = self.get_annealed_mask(seq_len, device)
            # Expand for batch
            annealed_mask = annealed_mask.unsqueeze(0).expand(batch_size, -1, -1)

            # Combine with padding mask if provided
            if attention_mask is not None:
                # Convert attention_mask to 3D
                padding_mask = attention_mask.unsqueeze(1).expand(-1, seq_len, -1)
                annealed_mask = annealed_mask * padding_mask
        else:
            # Use full bidirectional attention during inference
            annealed_mask = None

        # Forward through base model
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=annealed_mask if annealed_mask is not None else attention_mask,
            output_hidden_states=True,
        )

        return outputs.logits

    def update_step(self, step: int):
        """Update current training step for annealing."""
        self.current_step = step


class FoundationTrainer:
    """
    Trainer for SmolLM Phase 1 (Foundation) training.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: AutoTokenizer,
        dataset: ExercismDataset,
        checkpoint_manager: SeaweedFSCheckpointManager,
        config: Dict,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.dataset = dataset
        self.checkpoint_manager = checkpoint_manager
        self.config = config

        # Setup device
        self.device = torch.device(
            config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)

        # Setup optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.get("learning_rate", 1e-4),
            betas=(0.9, 0.999),
            weight_decay=config.get("weight_decay", 0.01),
        )

        # Setup loss
        self.loss_fn = ScoreEntropyLoss(
            vocab_size=tokenizer.vocab_size,
            num_timesteps=config.get("num_timesteps", 1000),
        )

        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_val_loss = float("inf")

        # Setup data loader
        self.dataloader = DataLoader(
            dataset,
            batch_size=config.get("batch_size", 8),
            shuffle=True,
            num_workers=config.get("num_workers", 4),
            pin_memory=True,
        )

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        epoch_losses = []
        epoch_metrics = {
            "perplexity": [],
            "token_accuracy": [],
            "discrete_entropy": [],
        }

        for batch_idx, batch in enumerate(self.dataloader):
            # Move batch to device
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)

            # Sample timesteps
            batch_size = input_ids.shape[0]
            timesteps = torch.randint(
                0, self.config.get("num_timesteps", 1000), (batch_size,), device=self.device
            )

            # Forward pass
            if isinstance(self.model, ARToDiffusionAdapter):
                self.model.update_step(self.global_step)
                logits = self.model(input_ids, timesteps, attention_mask)
            else:
                logits = self.model(input_ids, timesteps)

            # Calculate loss
            loss = self.loss_fn(logits, input_ids, timesteps, attention_mask)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.get("gradient_clip", 1.0)
            )

            self.optimizer.step()

            # Track metrics
            epoch_losses.append(loss.item())

            # Calculate additional metrics periodically
            if batch_idx % 10 == 0:
                with torch.no_grad():
                    metrics = calculate_sedd_metrics(
                        logits, input_ids, loss.item(), timesteps, self.device
                    )
                    for key, value in metrics.items():
                        if key in epoch_metrics:
                            epoch_metrics[key].append(value)

                # Log to MLflow
                if mlflow.active_run():
                    log_sedd_metrics(
                        metrics,
                        step=self.global_step,
                        prefix="train",
                    )

            self.global_step += 1

            # Checkpoint periodically
            if self.global_step % self.config.get("checkpoint_every", 1000) == 0:
                self.save_checkpoint()

            # Log progress
            if batch_idx % 100 == 0:
                logger.info(
                    f"Epoch {self.epoch} | Batch {batch_idx}/{len(self.dataloader)} | "
                    f"Loss: {loss.item():.4f} | Step: {self.global_step}"
                )

        # Calculate epoch averages
        avg_metrics = {
            "loss": np.mean(epoch_losses),
            "perplexity": np.mean(epoch_metrics["perplexity"])
            if epoch_metrics["perplexity"]
            else 0,
            "token_accuracy": np.mean(epoch_metrics["token_accuracy"])
            if epoch_metrics["token_accuracy"]
            else 0,
            "discrete_entropy": np.mean(epoch_metrics["discrete_entropy"])
            if epoch_metrics["discrete_entropy"]
            else 0,
        }

        return avg_metrics

    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint to SeaweedFS."""
        # Prepare metadata
        metadata = CheckpointMetadata(
            epoch=self.epoch,
            global_step=self.global_step,
            train_loss=self.best_val_loss,
            model_config=self.config,
            model_class=self.model.__class__.__name__,
            total_parameters=sum(p.numel() for p in self.model.parameters()),
            training_phase="foundation",
            phase_step=self.global_step,
        )

        # Save checkpoint
        checkpoint_name = None
        if is_best:
            checkpoint_name = f"best_foundation_model.pt"

        checkpoint_key = self.checkpoint_manager.save_checkpoint(
            self.model,
            self.optimizer,
            metadata,
            checkpoint_name=checkpoint_name,
        )

        logger.info(f"Saved checkpoint: {checkpoint_key}")

    def load_checkpoint(self, checkpoint_key: Optional[str] = None):
        """Load checkpoint from SeaweedFS."""
        if checkpoint_key is None:
            # Get latest checkpoint
            checkpoint_key = self.checkpoint_manager.get_latest_checkpoint(
                training_phase="foundation"
            )

        if checkpoint_key:
            logger.info(f"Loading checkpoint: {checkpoint_key}")
            checkpoint_data = self.checkpoint_manager.load_checkpoint(
                checkpoint_key,
                self.model,
                self.optimizer,
                map_location=self.device,
            )

            # Restore training state
            metadata = checkpoint_data["metadata"]
            self.epoch = metadata["epoch"]
            self.global_step = metadata["global_step"]
            self.best_val_loss = metadata["train_loss"]

            logger.info(f"Resumed from epoch {self.epoch}, step {self.global_step}")
            return True

        return False

    def train(self):
        """Main training loop."""
        # Try to resume from checkpoint
        resumed = self.load_checkpoint()

        # MLflow tracking
        with mlflow.start_run() as run:
            # Log configuration
            mlflow.log_params(
                {
                    "model_type": self.model.__class__.__name__,
                    "vocab_size": self.tokenizer.vocab_size,
                    "learning_rate": self.config.get("learning_rate", 1e-4),
                    "batch_size": self.config.get("batch_size", 8),
                    "num_epochs": self.config.get("num_epochs", 10),
                    "training_phase": "foundation",
                    "resumed": resumed,
                    "device": str(self.device),
                }
            )

            # Training loop
            for epoch in range(self.epoch, self.config.get("num_epochs", 10)):
                self.epoch = epoch
                logger.info(f"Starting epoch {epoch}")

                # Train epoch
                epoch_metrics = self.train_epoch()

                # Log epoch metrics
                for key, value in epoch_metrics.items():
                    mlflow.log_metric(f"epoch_{key}", value, step=epoch)

                logger.info(
                    f"Epoch {epoch} complete | "
                    f"Loss: {epoch_metrics['loss']:.4f} | "
                    f"Perplexity: {epoch_metrics['perplexity']:.2f} | "
                    f"Accuracy: {epoch_metrics['token_accuracy']:.3f}"
                )

                # Save checkpoint
                if epoch_metrics["loss"] < self.best_val_loss:
                    self.best_val_loss = epoch_metrics["loss"]
                    self.save_checkpoint(is_best=True)

                # Regular checkpoint
                self.save_checkpoint()

            logger.info("Training complete!")
            mlflow.log_metric("training_completed", 1.0)


def main():
    parser = argparse.ArgumentParser(description="SEDD Foundation Training")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("--use-ar-adapter", action="store_true", help="Use AR model adaptation")
    parser.add_argument(
        "--ar-model-name",
        type=str,
        default="Qwen/Qwen2.5-Coder-1.5B",
        help="Pretrained AR model to adapt",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--checkpoint-key", type=str, help="Specific checkpoint to resume from")
    args = parser.parse_args()

    # Load configuration
    with open(args.config) as f:
        config = json.load(f)

    # Initialize tokenizer
    if args.use_ar_adapter:
        tokenizer = AutoTokenizer.from_pretrained(args.ar_model_name)
    else:
        tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # Initialize dataset
    dataset = ExercismDataset(
        tokenizer=tokenizer,
        max_length=config.get("max_sequence_length", 512),
        languages=config.get("languages", None),  # None = all languages
    )

    logger.info(f"Loaded Exercism dataset with {len(dataset)} samples")

    # Initialize model
    if args.use_ar_adapter:
        # Load pretrained AR model and adapt it
        logger.info(f"Loading AR model: {args.ar_model_name}")
        base_model = AutoModelForCausalLM.from_pretrained(args.ar_model_name)
        model = ARToDiffusionAdapter(
            base_model=base_model,
            enable_shift=True,
            annealing_steps=config.get("annealing_steps", 100000),
        )
    else:
        # Train SEDD from scratch
        sedd_config = SEDDConfig(
            vocab_size=tokenizer.vocab_size,
            hidden_size=config.get("hidden_size", 768),
            num_layers=config.get("num_layers", 12),
            num_heads=config.get("num_heads", 12),
            max_position_embeddings=config.get("max_sequence_length", 512),
            num_timesteps=config.get("num_timesteps", 1000),
        )
        model = SEDDModel(sedd_config)

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model has {total_params:,} parameters")

    # Initialize checkpoint manager
    checkpoint_manager = SeaweedFSCheckpointManager(
        bucket_name="sedd-checkpoints",
        use_kubernetes_service=os.getenv("KUBERNETES_SERVICE_HOST") is not None,
    )

    # Initialize trainer
    trainer = FoundationTrainer(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        checkpoint_manager=checkpoint_manager,
        config=config,
    )

    # Train
    trainer.train()


if __name__ == "__main__":
    main()
