"""
Training script for Mercury diffusion model.
Implements the training loop with proper checkpointing and logging.
"""

import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader

from src.config import DatasetConfig, ModelConfig, TrainingConfig
from src.models.mercury import MercuryModel
from src.training.dataset import CodeDataset
from src.utils import (
    ComponentValidator,
    FileUtils,
    ModelUtils,
    ensure_directory,
    validate_components,
)

logger = logging.getLogger(__name__)


class MercuryTrainer:
    """
    Trainer for Mercury diffusion model.
    Handles training loop, checkpointing, and evaluation.
    """

    def __init__(
        self,
        learning_rate: float = 1e-4,
        batch_size: int = 8,
        num_epochs: int = 10,
        device: str = "cpu",
        log_interval: int = 100,
        gradient_clip_norm: Optional[float] = 1.0,
    ):
        """
        Initialize Mercury trainer.

        Args:
            learning_rate: Learning rate for optimizer
            batch_size: Batch size for training
            num_epochs: Number of training epochs
            device: Device to use (cpu, cuda, mps, auto)
            log_interval: How often to log training progress
            gradient_clip_norm: Max norm for gradient clipping (None to disable)
        """
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.device = self._resolve_device(device)
        self.log_interval = log_interval
        self.gradient_clip_norm = gradient_clip_norm

        # Initialize components
        self.model = None
        self.dataset = None
        self.train_dataloader = None
        self.optimizer = None

    def _resolve_device(self, device: str) -> str:
        """Resolve device string to actual device."""
        if device == "auto":
            # Auto-detect best available device
            if torch.cuda.is_available():
                resolved = "cuda"
                logger.info("Auto-detected device: CUDA")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                resolved = "mps"
                logger.info("Auto-detected device: MPS (Apple Silicon)")
            else:
                resolved = "cpu"
                logger.info("Auto-detected device: CPU")
            return resolved
        else:
            # Use specified device
            logger.info(f"Using specified device: {device}")
            return device

    def setup_model(
        self,
        config: Optional[ModelConfig] = None,
        vocab_size: Optional[int] = None,
        d_model: Optional[int] = None,
        num_layers: int = 6,
        timesteps: int = 1000,
        **kwargs,
    ):
        """
        Set up the Mercury model.

        Args:
            config: ModelConfig object (takes precedence over individual params)
            vocab_size: Size of the vocabulary (if None, inferred from dataset)
            d_model: Model dimension
            num_layers: Number of transformer layers
            timesteps: Number of diffusion timesteps
            **kwargs: Additional model parameters
        """
        # Handle legacy d_model parameter from tests
        # Handle legacy parameter names
        if "model_dim" in kwargs and d_model is None:
            d_model = kwargs.pop("model_dim")

        # Use config object if provided, otherwise use individual parameters
        if config is not None:
            # Extract parameters from config
            final_vocab_size = vocab_size if vocab_size is not None else config.vocab_size
            final_model_dim = config.d_model
            final_num_layers = config.num_layers
            final_timesteps = config.timesteps

            # Handle additional config parameters
            model_kwargs = {
                "num_heads": getattr(config, "num_heads", 8),
                "max_seq_len": getattr(config, "max_seq_len", 1024),
                "dropout": config.dropout,
                "schedule_type": getattr(config, "schedule_type", "cosine"),
                "beta_start": getattr(config, "beta_start", 1e-4),
                "beta_end": getattr(config, "beta_end", 0.02),
                **kwargs,
            }
        else:
            final_vocab_size = vocab_size
            final_model_dim = d_model if d_model is not None else 256
            final_num_layers = num_layers
            final_timesteps = timesteps
            model_kwargs = kwargs

        # Auto-infer vocab size from dataset if not provided
        if final_vocab_size is None:
            if self.dataset is None:
                raise ValueError(
                    "Dataset must be set up before model if vocab_size is not provided"
                )
            final_vocab_size = self.dataset.tokenizer.vocab_size

        self.model = MercuryModel(
            vocab_size=final_vocab_size,
            d_model=final_model_dim,
            num_layers=final_num_layers,
            timesteps=final_timesteps,
            **model_kwargs,
        )
        self.model.to(self.device)

    def setup_dataset(
        self,
        dataset_name: str = "code-search-net/code_search_net",
        language: str = "python",
        split: str = "train",
        max_length: int = 512,
        max_samples: Optional[int] = None,
        **kwargs,
    ):
        """
        Set up the training dataset.

        Args:
            dataset_name: HuggingFace dataset name
            language: Programming language
            split: Dataset split
            max_length: Maximum sequence length
            max_samples: Maximum number of samples
            **kwargs: Additional dataset parameters
        """
        self.dataset = CodeDataset(
            dataset_name=dataset_name,
            language=language,
            split=split,
            max_length=max_length,
            max_samples=max_samples,
            **kwargs,
        )

        # Collate function to handle variable sequence lengths
        def collate_fn(batch):
            """Collate function to pad sequences to the same length."""
            # Extract input_ids from batch dictionaries
            input_ids_list = [item["input_ids"] for item in batch]

            # Get the maximum length in the batch
            max_len = max(len(ids) for ids in input_ids_list)

            # Pad all sequences to max_len
            padded_batch = []
            for ids in input_ids_list:
                if len(ids) < max_len:
                    # Pad with zeros (or pad token if available)
                    padding = torch.zeros(max_len - len(ids), dtype=torch.long)
                    padded_ids = torch.cat([ids, padding])
                else:
                    padded_ids = ids[:max_len]  # Truncate if needed
                padded_batch.append(padded_ids)

            # Return in the same format as the dataset
            return {"input_ids": torch.stack(padded_batch)}

        self.train_dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,  # Keep simple for now
            pin_memory=True if self.device == "cuda" else False,  # Only pin memory for CUDA
            collate_fn=collate_fn,
        )

    def setup_optimizer(self, optimizer_class=torch.optim.Adam, **kwargs):
        """
        Set up the optimizer.

        Args:
            optimizer_class: Optimizer class to use
            **kwargs: Additional optimizer parameters
        """
        if self.model is None:
            raise ValueError("Model must be set up before optimizer")

        self.optimizer = optimizer_class(self.model.parameters(), lr=self.learning_rate, **kwargs)

    def training_step(self, batch) -> torch.Tensor:
        """
        Perform a single training step.

        Args:
            batch: Batch of training data

        Returns:
            Training loss
        """
        if self.model is None or self.optimizer is None:
            raise ValueError("Model and optimizer must be set up")

        # Move batch to device
        input_ids = batch["input_ids"].to(self.device)

        # Forward pass
        self.optimizer.zero_grad()
        loss = self.model.training_step(input_ids)

        # Backward pass
        loss.backward()

        # Apply gradient clipping if configured
        if self.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=self.gradient_clip_norm
            )

        self.optimizer.step()

        return loss

    def validation_step(self, batch) -> torch.Tensor:
        """
        Perform a single validation step.

        Args:
            batch: Batch of validation data

        Returns:
            Validation loss
        """
        if self.model is None:
            raise ValueError("Model must be set up")

        # Move batch to device
        input_ids = batch["input_ids"].to(self.device)

        # Forward pass (no gradients)
        with torch.no_grad():
            loss = self.model.training_step(input_ids)

        return loss

    def train_epoch(self, epoch: int) -> float:
        """
        Train for one epoch.

        Args:
            epoch: Current epoch number

        Returns:
            Average training loss for the epoch
        """
        if self.model is None or self.train_dataloader is None:
            raise ValueError("Model and dataloader must be set up")

        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(self.train_dataloader):
            loss = self.training_step(batch)
            total_loss += loss.item()
            num_batches += 1

            # Log progress
            if batch_idx % self.log_interval == 0:
                logger.info(
                    f"Epoch {epoch}, Batch {batch_idx}/{len(self.train_dataloader)}, "
                    f"Loss: {loss.item():.4f}"
                )

        avg_loss = total_loss / num_batches
        logger.info(f"Epoch {epoch} completed. Average loss: {avg_loss:.4f}")
        return avg_loss

    def save_checkpoint(self, checkpoint_path: Path, epoch: int, loss: float, **kwargs):
        """
        Save model checkpoint.

        Args:
            checkpoint_path: Path to save checkpoint
            epoch: Current epoch
            loss: Current loss
            **kwargs: Additional data to save
        """
        if self.model is None or self.optimizer is None:
            raise ValueError("Model and optimizer must be set up")

        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epoch": epoch,
            "loss": loss,
            **kwargs,
        }

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: Path) -> Tuple[int, float]:
        """
        Load model checkpoint.

        Args:
            checkpoint_path: Path to checkpoint

        Returns:
            Tuple of (epoch, loss)
        """
        if self.model is None or self.optimizer is None:
            raise ValueError("Model and optimizer must be set up")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        epoch = checkpoint["epoch"]
        loss = checkpoint["loss"]

        logger.info(f"Checkpoint loaded from {checkpoint_path}")
        return epoch, loss

    def generate_samples(
        self, num_samples: int = 1, max_length: int = 100, num_steps: int = 50
    ) -> torch.Tensor:
        """
        Generate samples from the model.

        Args:
            num_samples: Number of samples to generate
            max_length: Maximum sequence length
            num_steps: Number of diffusion steps

        Returns:
            Generated samples
        """
        if self.model is None:
            raise ValueError("Model must be set up")

        self.model.eval()
        with torch.no_grad():
            samples = self.model.sample(
                batch_size=num_samples, seq_len=max_length, num_steps=num_steps
            )
        return samples

    def train(
        self,
        save_checkpoints: bool = False,
        checkpoint_dir: Optional[Path] = None,
        save_interval: int = 1,
    ) -> List[float]:
        """
        Run full training loop.

        Args:
            save_checkpoints: Whether to save checkpoints
            checkpoint_dir: Directory to save checkpoints
            save_interval: How often to save checkpoints (epochs)

        Returns:
            List of average losses per epoch
        """
        if save_checkpoints and checkpoint_dir is None:
            checkpoint_dir = Path("checkpoints")

        if save_checkpoints:
            checkpoint_dir.mkdir(exist_ok=True)

        losses = []
        best_loss = float("inf")

        logger.info(f"Starting training for {self.num_epochs} epochs")
        start_time = time.time()

        for epoch in range(1, self.num_epochs + 1):
            # Train epoch
            avg_loss = self.train_epoch(epoch)
            losses.append(avg_loss)

            # Save checkpoint
            if save_checkpoints and epoch % save_interval == 0:
                checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
                self.save_checkpoint(checkpoint_path, epoch, avg_loss)

                # Save best model
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best_path = checkpoint_dir / "best_model.pt"
                    self.save_checkpoint(best_path, epoch, avg_loss)

        end_time = time.time()
        logger.info(f"Training completed in {end_time - start_time:.2f} seconds")

        return losses
