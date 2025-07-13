#!/usr/bin/env python3
"""
SEDD Training with Exercism Dataset
Trains the Score Entropy Discrete Diffusion model on diverse programming exercises
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

# Optional tracking imports
try:
    import mlflow

    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

try:
    import aim

    AIM_AVAILABLE = True
except ImportError:
    AIM_AVAILABLE = False
import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

from src.data.exercism_dataset import create_exercism_dataloader

# Import our implementations
from src.models.diffusion import NoiseSchedule
from src.models.sedd_losses import ConcreteScoreNetwork, ScoreEntropyLoss
from src.models.sedd_sampling import DiscreteTweedie, SEDDSampler

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SEDDExercismTrainer:
    """Trainer for SEDD model on Exercism programming dataset"""

    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Initialize tokenizer
        self.tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.vocab_size = len(self.tokenizer)

        # Initialize models
        self._init_models()

        # Initialize tracking
        self._init_tracking()

        logger.info(f"🚀 SEDD Exercism Trainer initialized on {self.device}")
        logger.info(f"📚 Vocabulary size: {self.vocab_size}")

    def _init_models(self):
        """Initialize diffusion models and components"""
        # Base language model (for initialization)
        self.base_model = GPT2LMHeadModel.from_pretrained("gpt2")
        self.base_model.resize_token_embeddings(self.vocab_size)

        # Noise schedule for discrete diffusion
        self.noise_schedule = NoiseSchedule(
            timesteps=self.config["sedd"]["timesteps"],
            schedule_type=self.config["sedd"]["schedule_type"],
            vocab_size=self.vocab_size,
        ).to(self.device)

        # Score network for SEDD
        self.score_network = ConcreteScoreNetwork(
            vocab_size=self.vocab_size,
            hidden_size=self.config["model"]["hidden_size"],
            num_layers=self.config["model"]["num_layers"],
            num_heads=self.config["model"]["num_heads"],
        ).to(self.device)

        # Score entropy loss
        self.sedd_loss = ScoreEntropyLoss(
            vocab_size=self.vocab_size, temperature=self.config["sedd"]["temperature"]
        ).to(self.device)

        # SEDD sampler for generation
        self.sampler = SEDDSampler(
            score_network=self.score_network,
            noise_schedule=self.noise_schedule,
            vocab_size=self.vocab_size,
        )

        # Optimizer
        self.optimizer = optim.AdamW(
            self.score_network.parameters(),
            lr=self.config["training"]["learning_rate"],
            weight_decay=self.config["training"]["weight_decay"],
        )

    def _init_tracking(self):
        """Initialize experiment tracking"""
        experiment_name = self.config["experiment"]["name"]

        # MLflow tracking
        if MLFLOW_AVAILABLE:
            try:
                mlflow.set_experiment(experiment_name)
                self.mlflow_run = mlflow.start_run()
                logger.info("✅ MLflow tracking initialized")
            except Exception as e:
                logger.warning(f"⚠️  MLflow error: {e}")
                self.mlflow_run = None
        else:
            logger.info("ℹ️  MLflow not available")
            self.mlflow_run = None

        # Aim tracking
        if AIM_AVAILABLE:
            try:
                self.aim_run = aim.Run(
                    repo=self.config["tracking"]["aim_repo"], experiment=experiment_name
                )
                self.aim_run["config"] = self.config
                logger.info("✅ Aim tracking initialized")
            except Exception as e:
                logger.warning(f"⚠️  Aim error: {e}")
                self.aim_run = None
        else:
            logger.info("ℹ️  Aim not available")
            self.aim_run = None

    def train_epoch(self, dataloader: DataLoader, epoch: int) -> dict:
        """Train for one epoch"""
        self.score_network.train()
        total_loss = 0.0
        total_sedd_loss = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(self.device)
            _ = batch["attention_mask"].to(self.device)  # attention_mask not used

            # Generate random timesteps
            batch_size = input_ids.size(0)
            timesteps = torch.randint(
                0, self.config["sedd"]["timesteps"], (batch_size,), device=self.device
            )

            # Forward diffusion (add noise)
            noisy_tokens, noise_level = self.noise_schedule.forward_diffusion(input_ids, timesteps)

            # Predict score ratios
            score_ratios = self.score_network(noisy_tokens, timesteps)

            # Compute SEDD loss
            sedd_loss = self.sedd_loss(score_ratios, input_ids, noisy_tokens, timesteps)

            # Backward pass
            self.optimizer.zero_grad()
            sedd_loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.score_network.parameters(), self.config["training"]["grad_clip"]
            )

            self.optimizer.step()

            # Accumulate losses
            total_loss += sedd_loss.item()
            total_sedd_loss += sedd_loss.item()
            num_batches += 1

            # Log progress
            if batch_idx % self.config["training"]["log_interval"] == 0:
                avg_loss = total_loss / (batch_idx + 1)
                logger.info(
                    f"Epoch {epoch}, Batch {batch_idx}/{len(dataloader)}, "
                    f"Loss: {avg_loss:.4f}, SEDD Loss: {sedd_loss.item():.4f}"
                )

                # Track metrics
                if self.aim_run:
                    self.aim_run.track(
                        sedd_loss.item(), name="batch_sedd_loss", step=batch_idx, epoch=epoch
                    )

        # Compute epoch averages
        avg_loss = total_loss / num_batches
        avg_sedd_loss = total_sedd_loss / num_batches

        return {"avg_loss": avg_loss, "avg_sedd_loss": avg_sedd_loss, "num_batches": num_batches}

    def evaluate(self, dataloader: DataLoader) -> dict:
        """Evaluate model on validation set"""
        self.score_network.eval()
        total_loss = 0.0
        total_sedd_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(self.device)
                _ = batch["attention_mask"].to(self.device)  # attention_mask not used

                # Generate random timesteps
                batch_size = input_ids.size(0)
                timesteps = torch.randint(
                    0, self.config["sedd"]["timesteps"], (batch_size,), device=self.device
                )

                # Forward diffusion
                noisy_tokens, noise_level = self.noise_schedule.forward_diffusion(
                    input_ids, timesteps
                )

                # Predict score ratios
                score_ratios = self.score_network(noisy_tokens, timesteps)

                # Compute loss
                sedd_loss = self.sedd_loss(score_ratios, input_ids, noisy_tokens, timesteps)

                total_loss += sedd_loss.item()
                total_sedd_loss += sedd_loss.item()
                num_batches += 1

        return {
            "avg_loss": total_loss / num_batches,
            "avg_sedd_loss": total_sedd_loss / num_batches,
            "num_batches": num_batches,
        }

    def generate_samples(self, num_samples: int = 5, max_length: int = 128) -> list:
        """Generate samples using SEDD for evaluation"""
        self.score_network.eval()

        samples = []
        with torch.no_grad():
            for i in range(num_samples):
                # Generate random initial tokens
                _ = torch.randint(
                    0, self.vocab_size, (1, max_length), device=self.device
                )  # initial_tokens not used

                # Sample using SEDD
                generated_tokens = self.sampler.sample(
                    shape=(1, max_length), num_steps=50, temperature=0.8
                )

                # Decode
                generated_text = self.tokenizer.decode(
                    generated_tokens[0], skip_special_tokens=True
                )

                samples.append(
                    {
                        "sample_id": i,
                        "generated_text": generated_text,
                        "length": len(generated_text),
                    }
                )

        return samples

    def save_checkpoint(self, epoch: int, metrics: dict):
        """Save model checkpoint"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.score_network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "noise_schedule_state_dict": self.noise_schedule.state_dict(),
            "config": self.config,
            "metrics": metrics,
        }

        checkpoint_path = (
            Path(self.config["training"]["checkpoint_dir"]) / f"sedd_exercism_epoch_{epoch}.pt"
        )
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"💾 Checkpoint saved: {checkpoint_path}")

        # Log to MLflow
        if self.mlflow_run and MLFLOW_AVAILABLE:
            mlflow.log_artifact(str(checkpoint_path))

    def train(self):
        """Main training loop"""
        logger.info("🚀 Starting SEDD training on Exercism dataset...")

        # Create data loaders
        train_loader = create_exercism_dataloader(
            data_path=self.config["data"]["train_path"],
            batch_size=self.config["training"]["batch_size"],
            max_length=self.config["data"]["max_length"],
            languages=self.config["data"].get("languages"),
            paradigms=self.config["data"].get("paradigms"),
            shuffle=True,
        )

        val_loader = create_exercism_dataloader(
            data_path=self.config["data"]["val_path"],
            batch_size=self.config["training"]["batch_size"],
            max_length=self.config["data"]["max_length"],
            languages=self.config["data"].get("languages"),
            paradigms=self.config["data"].get("paradigms"),
            shuffle=False,
        )

        logger.info(f"📊 Training samples: {len(train_loader.dataset)}")
        logger.info(f"📊 Validation samples: {len(val_loader.dataset)}")

        # Training loop
        best_val_loss = float("inf")

        for epoch in range(self.config["training"]["epochs"]):
            logger.info(f"\n🔄 Epoch {epoch+1}/{self.config['training']['epochs']}")

            # Train
            train_metrics = self.train_epoch(train_loader, epoch)

            # Evaluate
            val_metrics = self.evaluate(val_loader)

            # Generate samples
            if epoch % self.config["training"]["sample_interval"] == 0:
                samples = self.generate_samples()
                logger.info(f"🎯 Generated {len(samples)} samples")

                # Log first sample
                if samples:
                    logger.info(f"Sample: {samples[0]['generated_text'][:200]}...")

            # Log metrics
            logger.info(
                f"Train Loss: {train_metrics['avg_loss']:.4f}, "
                f"Val Loss: {val_metrics['avg_loss']:.4f}"
            )

            # Track metrics
            if self.mlflow_run and MLFLOW_AVAILABLE:
                mlflow.log_metrics(
                    {
                        "train_loss": train_metrics["avg_loss"],
                        "train_sedd_loss": train_metrics["avg_sedd_loss"],
                        "val_loss": val_metrics["avg_loss"],
                        "val_sedd_loss": val_metrics["avg_sedd_loss"],
                    },
                    step=epoch,
                )

            if self.aim_run:
                self.aim_run.track(train_metrics["avg_loss"], name="train_loss", epoch=epoch)
                self.aim_run.track(val_metrics["avg_loss"], name="val_loss", epoch=epoch)

            # Save checkpoint
            if val_metrics["avg_loss"] < best_val_loss:
                best_val_loss = val_metrics["avg_loss"]
                self.save_checkpoint(epoch, {**train_metrics, **val_metrics})
                logger.info(f"✅ New best validation loss: {best_val_loss:.4f}")

        logger.info("🎉 Training completed!")

        # Close tracking
        if self.mlflow_run and MLFLOW_AVAILABLE:
            mlflow.end_run()
        if self.aim_run and AIM_AVAILABLE:
            self.aim_run.close()


def load_config(config_path: str) -> dict:
    """Load training configuration"""
    if Path(config_path).exists():
        with open(config_path) as f:
            return json.load(f)
    else:
        # Default configuration
        return {
            "model": {"hidden_size": 768, "num_layers": 6, "num_heads": 12},
            "training": {
                "batch_size": 16,
                "learning_rate": 1e-4,
                "weight_decay": 0.01,
                "epochs": 10,
                "grad_clip": 1.0,
                "log_interval": 50,
                "sample_interval": 2,
                "checkpoint_dir": "checkpoints/sedd_exercism",
            },
            "sedd": {"timesteps": 100, "schedule_type": "uniform", "temperature": 1.0},
            "data": {
                "train_path": "data/datasets/exercism_training_data.json",
                "val_path": "data/datasets/exercism_training_data.json",
                "max_length": 256,
                "languages": None,
                "paradigms": None,
            },
            "experiment": {"name": "sedd_exercism_v1"},
            "tracking": {"aim_repo": ".aim"},
        }


def main():
    parser = argparse.ArgumentParser(description="Train SEDD on Exercism dataset")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sedd_exercism.json",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/datasets/exercism_training_data.json",
        help="Path to Exercism training data",
    )
    parser.add_argument("--epochs", type=int, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, help="Training batch size")
    parser.add_argument("--learning-rate", type=float, help="Learning rate")

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Override with command line arguments
    if args.data_path:
        config["data"]["train_path"] = args.data_path
        config["data"]["val_path"] = args.data_path  # Using same for now
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    if args.learning_rate:
        config["training"]["learning_rate"] = args.learning_rate

    # Add timestamp to experiment name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config["experiment"]["name"] = f"sedd_exercism_{timestamp}"

    # Initialize and train
    trainer = SEDDExercismTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
