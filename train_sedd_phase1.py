#!/usr/bin/env python3
"""
SEDD Phase 1 Training - Local Version
Foundation training with score entropy loss on Exercism dataset
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT))

# Try to import MLflow
try:
    import mlflow
    import mlflow.pytorch

    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logger.warning("MLflow not available, continuing without experiment tracking")

from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

from src.data.exercism_dataset import ExercismDataset
from src.models.diffusion import NoiseSchedule
from src.models.sedd_losses import ConcreteScoreNetwork, ScoreEntropyLoss
from src.models.sedd_sampling import DiscreteTweedie, SEDDSampler

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class SEDDTrainer:
    """Local trainer for SEDD Phase 1"""

    def __init__(self, config_path: str):
        # Load config
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Initialize components
        self._setup_model()
        self._setup_dataset()
        self._setup_training()

    def _setup_model(self):
        """Initialize SEDD model components"""
        logger.info("Setting up SEDD model...")

        # Create base GPT2 model
        gpt2_config = GPT2Config(
            vocab_size=self.config["model"]["vocab_size"],
            n_positions=self.config["model"]["max_position_embeddings"],
            n_embd=self.config["model"]["hidden_size"],
            n_layer=self.config["model"]["num_layers"],
            n_head=self.config["model"]["num_heads"],
            n_inner=self.config["model"]["intermediate_size"],
            resid_pdrop=self.config["model"]["dropout"],
            embd_pdrop=self.config["model"]["dropout"],
            attn_pdrop=self.config["model"]["dropout"],
        )

        base_model = GPT2LMHeadModel(gpt2_config)

        # Create score network
        self.score_network = ConcreteScoreNetwork(
            backbone=base_model,
            vocab_size=self.config["model"]["vocab_size"],
            hidden_size=self.config["model"]["hidden_size"],
            time_embed_dim=self.config["sedd"]["score_network"]["time_embed_dim"],
        ).to(self.device)

        # Initialize noise schedule
        self.noise_schedule = NoiseSchedule(
            schedule_type=self.config["diffusion"]["schedule_type"],
            timesteps=self.config["diffusion"]["timesteps"],
            vocab_size=self.config["model"]["vocab_size"],
        ).to(self.device)

        # Initialize loss
        self.loss_fn = ScoreEntropyLoss(
            vocab_size=self.config["model"]["vocab_size"],
            weight_scheme="uniform",
        )

        # Initialize sampler for evaluation
        self.sampler = SEDDSampler(
            score_network=self.score_network,
            noise_schedule=self.noise_schedule,
            vocab_size=self.config["model"]["vocab_size"],
            sampling_method=self.config["sedd"]["sampling"]["method"],
        )

        logger.info(
            f"Model initialized with {sum(p.numel() for p in self.score_network.parameters())/1e6:.1f}M parameters"
        )

    def _setup_dataset(self):
        """Initialize Exercism dataset"""
        logger.info("Setting up Exercism dataset...")

        # Initialize tokenizer
        self.tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Create dataset
        self.train_dataset = ExercismDataset(
            languages=self.config["dataset"]["languages"],
            paradigms=self.config["dataset"]["paradigms"],
            tokenizer=self.tokenizer,
            max_length=self.config["dataset"]["max_length"],
            min_length=self.config["dataset"]["min_length"],
            cache_dir=self.config["dataset"]["cache_dir"],
            split="train",
        )

        self.val_dataset = ExercismDataset(
            languages=self.config["dataset"]["languages"],
            paradigms=self.config["dataset"]["paradigms"],
            tokenizer=self.tokenizer,
            max_length=self.config["dataset"]["max_length"],
            min_length=self.config["dataset"]["min_length"],
            cache_dir=self.config["dataset"]["cache_dir"],
            split="validation",
        )

        # Create dataloaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config["training"]["batch_size"],
            shuffle=True,
            num_workers=self.config["dataset"]["num_workers"],
            pin_memory=True,
            drop_last=True,
        )

        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config["evaluation"]["eval_batch_size"],
            shuffle=False,
            num_workers=2,
            pin_memory=True,
        )

        logger.info(
            f"Dataset loaded: {len(self.train_dataset)} train, {len(self.val_dataset)} val samples"
        )

    def _setup_training(self):
        """Initialize training components"""
        # Optimizer
        self.optimizer = optim.AdamW(
            self.score_network.parameters(),
            lr=self.config["training"]["learning_rate"],
            weight_decay=0.01,
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config["training"]["max_steps"],
            eta_min=self.config["training"]["lr_min"],
        )

        # Mixed precision
        self.scaler = torch.cuda.amp.GradScaler() if self.config["training"]["fp16"] else None

        # Tracking
        self.global_step = 0
        self.best_val_loss = float("inf")

        # Initialize MLflow
        if MLFLOW_AVAILABLE:
            mlflow_uri = "http://<gpu-host>:30500"
            try:
                mlflow.set_tracking_uri(mlflow_uri)
                mlflow.set_experiment("sedd_phase1_training")
                mlflow.start_run(run_name=self.config["experiment"]["name"])

                # Log config
                mlflow.log_params(
                    {
                        "model_type": self.config["model"]["type"],
                        "vocab_size": self.config["model"]["vocab_size"],
                        "hidden_size": self.config["model"]["hidden_size"],
                        "num_layers": self.config["model"]["num_layers"],
                        "batch_size": self.config["training"]["batch_size"],
                        "learning_rate": self.config["training"]["learning_rate"],
                        "max_steps": self.config["training"]["max_steps"],
                        "device": str(self.device),
                    }
                )

                logger.info(f"MLflow tracking enabled at {mlflow_uri}")
            except Exception as e:
                logger.warning(f"Failed to connect to MLflow: {e}")
                MLFLOW_AVAILABLE = False

    def train_epoch(self, epoch: int):
        """Train for one epoch"""
        self.score_network.train()
        epoch_loss = 0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for batch_idx, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(self.device)

            # Sample timesteps
            batch_size = input_ids.shape[0]
            t = torch.randint(
                0, self.config["diffusion"]["timesteps"], (batch_size,), device=self.device
            )

            # Forward pass
            with torch.cuda.amp.autocast() if self.scaler else torch.no_grad():
                # For now, use a simplified loss computation
                # Full SEDD loss requires computing transition probabilities
                scores = self.score_network(input_ids, t)

                # Simple cross-entropy loss as placeholder
                # TODO: Implement full score entropy loss
                loss = F.cross_entropy(
                    scores.reshape(-1, self.config["model"]["vocab_size"]), input_ids.reshape(-1)
                )

            # Backward pass
            if self.scaler:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Gradient accumulation
            if (batch_idx + 1) % self.config["training"]["gradient_accumulation_steps"] == 0:
                if self.scaler:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.optimizer.zero_grad()
                self.scheduler.step()
                self.global_step += 1

                # Update progress bar
                pbar.set_postfix(
                    {
                        "loss": f"{loss.item():.4f}",
                        "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}",
                        "step": self.global_step,
                    }
                )

                # Logging
                if self.global_step % self.config["training"]["log_every"] == 0:
                    logger.info(
                        f"Step {self.global_step}: loss={loss.item():.4f}, "
                        f"lr={self.optimizer.param_groups[0]['lr']:.2e}"
                    )

                    # Save metrics to file
                    metrics = {
                        "step": self.global_step,
                        "loss": loss.item(),
                        "lr": self.optimizer.param_groups[0]["lr"],
                        "epoch": epoch,
                        "timestamp": datetime.now().isoformat(),
                    }

                    metrics_file = Path(self.config["logging"]["log_dir"]) / "metrics.jsonl"
                    with open(metrics_file, "a") as f:
                        import json

                        f.write(json.dumps(metrics) + "\n")

                    # Log to MLflow
                    if MLFLOW_AVAILABLE:
                        try:
                            mlflow.log_metrics(
                                {
                                    "train_loss": loss.item(),
                                    "learning_rate": self.optimizer.param_groups[0]["lr"],
                                },
                                step=self.global_step,
                            )
                        except:
                            pass

                # Evaluation
                if self.global_step % self.config["training"]["eval_every"] == 0:
                    self.evaluate()

                # Checkpointing
                if self.global_step % self.config["training"]["save_every"] == 0:
                    self.save_checkpoint()

                # Check if done
                if self.global_step >= self.config["training"]["max_steps"]:
                    logger.info("Reached maximum steps!")
                    return True

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches
        logger.info(f"Epoch {epoch} complete. Average loss: {avg_loss:.4f}")
        return False

    def evaluate(self):
        """Evaluate model on validation set"""
        logger.info("Running evaluation...")
        self.score_network.eval()

        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Evaluating"):
                input_ids = batch["input_ids"].to(self.device)
                batch_size = input_ids.shape[0]

                # Sample timesteps uniformly for evaluation
                t = torch.randint(
                    0, self.config["diffusion"]["timesteps"], (batch_size,), device=self.device
                )

                # Compute scores and loss
                scores = self.score_network(input_ids, t)
                loss = F.cross_entropy(
                    scores.reshape(-1, self.config["model"]["vocab_size"]), input_ids.reshape(-1)
                )
                total_loss += loss.item()
                num_batches += 1

        avg_val_loss = total_loss / num_batches
        logger.info(f"Validation loss: {avg_val_loss:.4f}")

        # Save best model
        if avg_val_loss < self.best_val_loss:
            self.best_val_loss = avg_val_loss
            self.save_checkpoint(is_best=True)
            logger.info("New best model saved!")

        # Generate samples
        if self.config["evaluation"]["sample_during_eval"]:
            self.generate_samples()

        self.score_network.train()

    def generate_samples(self):
        """Generate sample outputs for quality check"""
        logger.info("Generating samples...")

        for i in range(self.config["evaluation"]["num_eval_samples"]):
            # Start from noise
            seq_length = 128  # Fixed length for now
            x_T = torch.randint(
                0, self.config["model"]["vocab_size"], (1, seq_length), device=self.device
            )

            # Generate
            generated = self.sampler.sample(
                x_T, steps=self.config["sedd"]["sampling"]["predictor_steps"]
            )

            # Decode
            text = self.tokenizer.decode(generated[0], skip_special_tokens=True)
            logger.info(f"Sample {i+1}: {text[:200]}...")

    def save_checkpoint(self, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            "global_step": self.global_step,
            "model_state_dict": self.score_network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "config": self.config,
            "best_val_loss": self.best_val_loss,
        }

        # Save regular checkpoint
        checkpoint_path = (
            Path(self.config["checkpoint"]["save_dir"]) / f"checkpoint_step_{self.global_step}.pt"
        )
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved to {checkpoint_path}")

        # Save best checkpoint
        if is_best:
            best_path = Path(self.config["checkpoint"]["save_dir"]) / "best_model.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Best model saved to {best_path}")

    def train(self):
        """Main training loop"""
        logger.info("Starting SEDD Phase 1 training...")
        logger.info(f"Training for {self.config['training']['max_steps']} steps")

        epoch = 0
        while self.global_step < self.config["training"]["max_steps"]:
            epoch += 1
            done = self.train_epoch(epoch)
            if done:
                break

        logger.info("Training complete!")
        self.save_checkpoint()

        # Final evaluation
        self.evaluate()


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sedd_phase1_20250713_195124.yaml",
        help="Path to config file",
    )
    args = parser.parse_args()

    # Create necessary directories
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        return

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    os.makedirs(config["checkpoint"]["save_dir"], exist_ok=True)
    os.makedirs(config["logging"]["log_dir"], exist_ok=True)

    # Start training
    trainer = SEDDTrainer(args.config)
    trainer.train()


if __name__ == "__main__":
    main()
