#!/usr/bin/env python3
"""
Small-scale training pipeline for SEDD validation.
Trains both baseline and SEDD models for comparison.
"""

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from src.models.diffusion import NoiseSchedule
from src.models.sedd_infilling import AdvancedInfillingDemo
from src.models.sedd_losses import ConcreteScoreNetwork, ScoreEntropyLoss
from src.models.sedd_sampling import SEDDSampler

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for small-scale training."""

    vocab_size: int = 1000
    seq_len: int = 32
    hidden_size: int = 128
    num_layers: int = 4
    num_heads: int = 8

    batch_size: int = 16
    learning_rate: float = 1e-4
    num_epochs: int = 5

    # SEDD-specific
    timesteps: int = 50
    schedule_type: str = "uniform"  # or "absorb"

    # Evaluation
    eval_every: int = 100
    num_eval_samples: int = 32

    # Output
    save_dir: str = "sedd_small_training"
    device: str = "auto"


class SimpleTokenDataset(Dataset):
    """Simple synthetic dataset for training validation."""

    def __init__(self, vocab_size: int, seq_len: int, num_samples: int = 1000):
        self.vocab_size = vocab_size
        self.seq_len = seq_len

        # Generate synthetic sequences with some patterns
        self.data = []

        for _ in range(num_samples):
            # Create sequences with some structure
            if torch.rand(1).item() < 0.3:
                # Pattern 1: Repeating tokens
                base_token = torch.randint(0, vocab_size, (1,))
                seq = base_token.repeat(seq_len)
                # Add some noise
                noise_mask = torch.rand(seq_len) < 0.2
                seq[noise_mask] = torch.randint(0, vocab_size, (noise_mask.sum(),))

            elif torch.rand(1).item() < 0.5:
                # Pattern 2: Gradual increase
                start = torch.randint(0, vocab_size // 2, (1,)).item()
                seq = torch.arange(start, start + seq_len) % vocab_size

            else:
                # Pattern 3: Random (baseline)
                seq = torch.randint(0, vocab_size, (seq_len,))

            self.data.append(seq)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class SimpleTransformer(nn.Module):
    """Simple transformer for SEDD training."""

    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int, num_heads: int):
        super().__init__()
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.pos_embedding = nn.Embedding(1000, hidden_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids, attention_mask=None):
        batch_size, seq_len = input_ids.shape

        # Embeddings
        token_emb = self.embedding(input_ids)
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.pos_embedding(pos_ids)

        hidden_states = token_emb + pos_emb

        # Transform attention mask
        if attention_mask is not None:
            attention_mask = attention_mask == 0

        # Transformer
        hidden_states = self.transformer(hidden_states, src_key_padding_mask=attention_mask)
        hidden_states = self.layer_norm(hidden_states)

        # Return in expected format
        class Output:
            def __init__(self, hidden_states):
                self.last_hidden_state = hidden_states

        return Output(hidden_states)


class BaselineDiffusionTrainer:
    """Trainer for baseline continuous diffusion model."""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = self._get_device(config.device)

        # Create model
        self.backbone = SimpleTransformer(
            config.vocab_size, config.hidden_size, config.num_layers, config.num_heads
        ).to(self.device)

        # Simple output head for baseline
        self.output_head = nn.Linear(config.hidden_size, config.vocab_size).to(self.device)

        # Standard cross-entropy loss
        self.criterion = nn.CrossEntropyLoss()

        # Optimizer
        params = list(self.backbone.parameters()) + list(self.output_head.parameters())
        self.optimizer = optim.Adam(params, lr=config.learning_rate)

        # Continuous noise schedule
        self.noise_schedule = NoiseSchedule(
            timesteps=config.timesteps, schedule_type="cosine"  # Use cosine for baseline
        )

    def _get_device(self, device_str: str) -> torch.device:
        if device_str == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_str)

    def train_step(self, batch: torch.Tensor) -> float:
        """Single training step for baseline model."""
        batch = batch.to(self.device)
        batch_size, seq_len = batch.shape

        self.optimizer.zero_grad()

        # Sample timesteps
        t = torch.randint(1, self.config.timesteps, (batch_size,), device=self.device)

        # Convert tokens to embeddings for continuous diffusion
        token_emb = self.backbone.embedding(batch)  # [batch, seq, hidden]

        # Apply continuous forward diffusion to embeddings
        x_t, noise = self.noise_schedule.forward_diffusion(token_emb, t)

        # Predict noise
        backbone_out = self.backbone.transformer(x_t)
        _ = self.output_head(backbone_out)  # noise_pred not used [batch, seq, vocab_size]

        # For baseline, we'll use a different approach - predict the clean tokens instead
        # Get original embeddings and compute loss on that
        clean_emb_pred = self.output_head(backbone_out)  # [batch, seq, vocab_size]

        # Convert clean tokens to one-hot for MSE
        clean_onehot = torch.nn.functional.one_hot(
            batch, num_classes=self.config.vocab_size
        ).float()

        # MSE loss on clean token prediction
        loss = nn.MSELoss()(clean_emb_pred, clean_onehot)

        loss.backward()
        self.optimizer.step()

        return loss.item()

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate baseline model."""
        self.backbone.eval()
        self.output_head.eval()

        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(self.device)
                batch_size, seq_len = batch.shape

                # Sample timesteps
                t = torch.randint(1, self.config.timesteps, (batch_size,), device=self.device)

                # Convert tokens to embeddings for continuous diffusion
                token_emb = self.backbone.embedding(batch)

                # Apply continuous forward diffusion to embeddings
                x_t, noise = self.noise_schedule.forward_diffusion(token_emb, t)

                # Predict clean tokens
                backbone_out = self.backbone.transformer(x_t)
                clean_pred = self.output_head(backbone_out)

                # Convert clean tokens to one-hot
                clean_onehot = torch.nn.functional.one_hot(
                    batch, num_classes=self.config.vocab_size
                ).float()

                # Compute loss
                loss = nn.MSELoss()(clean_pred, clean_onehot)
                total_loss += loss.item()
                num_batches += 1

        self.backbone.train()
        self.output_head.train()

        return {"loss": total_loss / num_batches}


class SEDDTrainer:
    """Trainer for SEDD model with score entropy loss."""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = self._get_device(config.device)

        # Create components
        self.backbone = SimpleTransformer(
            config.vocab_size, config.hidden_size, config.num_layers, config.num_heads
        ).to(self.device)

        self.score_network = ConcreteScoreNetwork(
            backbone=self.backbone, vocab_size=config.vocab_size, hidden_size=config.hidden_size
        ).to(self.device)

        # SEDD loss
        self.criterion = ScoreEntropyLoss(vocab_size=config.vocab_size)

        # Optimizer
        self.optimizer = optim.Adam(self.score_network.parameters(), lr=config.learning_rate)

        # Discrete diffusion schedule
        self.noise_schedule = NoiseSchedule(
            timesteps=config.timesteps,
            schedule_type=config.schedule_type,
            vocab_size=config.vocab_size,
        )

        # Create transition matrix for sampling
        self.transition_matrix = self._create_transition_matrix()

    def _get_device(self, device_str: str) -> torch.device:
        if device_str == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_str)

    def _create_transition_matrix(self):
        """Create mock transition matrix for sampling."""

        class MockTransitionMatrix:
            def __init__(self, vocab_size):
                self.vocab_size = vocab_size

            def get_stationary_distribution(self):
                return torch.ones(self.vocab_size) / self.vocab_size

            def matrix_exponential(self, t):
                if t.dim() == 0:
                    t = t.unsqueeze(0)
                _ = t.shape[0]  # batch_size not used

                matrices = []
                for t_val in t:
                    t_val = t_val.item()
                    decay = torch.exp(torch.tensor(-2.0 * t_val))

                    matrix = torch.eye(self.vocab_size) * decay
                    uniform_part = torch.ones(self.vocab_size, self.vocab_size) / self.vocab_size
                    matrix += (1 - decay) * uniform_part

                    matrices.append(matrix)

                return torch.stack(matrices)

        return MockTransitionMatrix(self.config.vocab_size)

    def train_step(self, batch: torch.Tensor) -> float:
        """Single training step for SEDD model."""
        batch = batch.to(self.device)
        batch_size, seq_len = batch.shape

        self.optimizer.zero_grad()

        # Sample timesteps
        t = torch.randint(1, self.config.timesteps, (batch_size,), device=self.device)

        # Apply discrete forward diffusion
        x_noisy = self.noise_schedule.discrete_forward_diffusion(batch, t)

        # Compute transition probabilities
        transition_probs = self.noise_schedule.compute_transition_probs(t)

        # Get batch transition probabilities for each position
        batch_trans_probs = torch.zeros(
            batch_size, seq_len, self.config.vocab_size, device=self.device
        )
        for b in range(batch_size):
            for s in range(seq_len):
                clean_token = batch[b, s]
                batch_trans_probs[b, s] = transition_probs[b, clean_token]

        # Get scores from network
        t_normalized = t.float() / self.config.timesteps
        scores = self.score_network(x_noisy, t_normalized)

        # Compute SEDD loss
        loss = self.criterion(scores, x_noisy, batch, batch_trans_probs)

        loss.backward()
        self.optimizer.step()

        return loss.item()

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate SEDD model."""
        self.score_network.eval()

        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(self.device)
                batch_size, seq_len = batch.shape

                # Sample timesteps
                t = torch.randint(1, self.config.timesteps, (batch_size,), device=self.device)

                # Apply discrete forward diffusion
                x_noisy = self.noise_schedule.discrete_forward_diffusion(batch, t)

                # Compute transition probabilities
                transition_probs = self.noise_schedule.compute_transition_probs(t)

                # Get batch transition probabilities for each position
                batch_trans_probs = torch.zeros(
                    batch_size, seq_len, self.config.vocab_size, device=self.device
                )
                for b in range(batch_size):
                    for s in range(seq_len):
                        clean_token = batch[b, s]
                        batch_trans_probs[b, s] = transition_probs[b, clean_token]

                # Get scores from network
                t_normalized = t.float() / self.config.timesteps
                scores = self.score_network(x_noisy, t_normalized)

                # Compute SEDD loss
                loss = self.criterion(scores, x_noisy, batch, batch_trans_probs)
                total_loss += loss.item()
                num_batches += 1

                if num_batches >= 10:  # Limit eval time
                    break

        self.score_network.train()

        return {"loss": total_loss / num_batches}

    def sample(self, num_samples: int, seq_len: int) -> torch.Tensor:
        """Generate samples using SEDD."""
        sampler = SEDDSampler(
            score_network=self.score_network,
            transition_matrix=self.transition_matrix,
            vocab_size=self.config.vocab_size,
            num_steps=10,  # Small for speed
            sampler_type="tweedie",
        )

        return sampler.sample(num_samples, seq_len, self.device)


def create_dataloaders(config: TrainingConfig) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders."""
    train_dataset = SimpleTokenDataset(config.vocab_size, config.seq_len, num_samples=800)
    val_dataset = SimpleTokenDataset(config.vocab_size, config.seq_len, num_samples=200)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,  # Single thread for simplicity
    )

    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader


def run_training_comparison(config: TrainingConfig) -> Dict[str, any]:
    """Run training comparison between baseline and SEDD."""
    logger.info("Starting small-scale training comparison...")

    # Create output directory
    os.makedirs(config.save_dir, exist_ok=True)

    # Create dataloaders
    train_loader, val_loader = create_dataloaders(config)
    logger.info(
        f"Created datasets: {len(train_loader.dataset)} train, {len(val_loader.dataset)} val"
    )

    # Initialize trainers
    baseline_trainer = BaselineDiffusionTrainer(config)
    sedd_trainer = SEDDTrainer(config)

    logger.info(f"Training on device: {baseline_trainer.device}")

    # Training results
    results = {
        "config": config.__dict__,
        "baseline": {"train_losses": [], "val_losses": []},
        "sedd": {"train_losses": [], "val_losses": []},
        "timing": {"baseline": [], "sedd": []},
    }

    # Training loop
    for epoch in range(config.num_epochs):
        logger.info(f"\nEpoch {epoch + 1}/{config.num_epochs}")

        # Train baseline
        logger.info("Training baseline model...")
        start_time = time.time()
        baseline_train_loss = 0
        baseline_steps = 0

        for batch in train_loader:
            loss = baseline_trainer.train_step(batch)
            baseline_train_loss += loss
            baseline_steps += 1

        baseline_time = time.time() - start_time
        baseline_train_loss /= baseline_steps

        # Evaluate baseline
        baseline_val_metrics = baseline_trainer.evaluate(val_loader)

        # Train SEDD
        logger.info("Training SEDD model...")
        start_time = time.time()
        sedd_train_loss = 0
        sedd_steps = 0

        for batch in train_loader:
            loss = sedd_trainer.train_step(batch)
            sedd_train_loss += loss
            sedd_steps += 1

        sedd_time = time.time() - start_time
        sedd_train_loss /= sedd_steps

        # Evaluate SEDD
        sedd_val_metrics = sedd_trainer.evaluate(val_loader)

        # Log results
        logger.info(
            f"Baseline - Train: {baseline_train_loss:.4f}, Val: {baseline_val_metrics['loss']:.4f}, Time: {baseline_time:.2f}s"
        )
        logger.info(
            f"SEDD     - Train: {sedd_train_loss:.4f}, Val: {sedd_val_metrics['loss']:.4f}, Time: {sedd_time:.2f}s"
        )

        # Store results
        results["baseline"]["train_losses"].append(baseline_train_loss)
        results["baseline"]["val_losses"].append(baseline_val_metrics["loss"])
        results["sedd"]["train_losses"].append(sedd_train_loss)
        results["sedd"]["val_losses"].append(sedd_val_metrics["loss"])
        results["timing"]["baseline"].append(baseline_time)
        results["timing"]["sedd"].append(sedd_time)

    # Generate samples for comparison
    logger.info("\nGenerating samples for comparison...")

    # SEDD samples
    sedd_samples = sedd_trainer.sample(config.num_eval_samples, config.seq_len)

    # Basic quality metrics
    sedd_unique = torch.unique(sedd_samples, dim=0).shape[0]
    sedd_diversity = sedd_unique / config.num_eval_samples

    results["generation"] = {
        "sedd_samples": sedd_samples.tolist(),
        "sedd_diversity": sedd_diversity,
    }

    logger.info(
        f"SEDD diversity: {sedd_diversity:.3f} ({sedd_unique}/{config.num_eval_samples} unique)"
    )

    # Save results
    results_path = os.path.join(config.save_dir, "training_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Results saved to {results_path}")

    return results


def test_infilling_on_trained_model(config: TrainingConfig, sedd_trainer: SEDDTrainer):
    """Test infilling capabilities on the trained SEDD model."""
    logger.info("Testing infilling on trained model...")

    # Create infilling demo system
    sampler = SEDDSampler(
        score_network=sedd_trainer.score_network,
        transition_matrix=sedd_trainer.transition_matrix,
        vocab_size=config.vocab_size,
        num_steps=10,
    )

    demo_system = AdvancedInfillingDemo(sampler)

    # Run infilling demos
    device = sedd_trainer.device
    infilling_results = demo_system.run_all_demos(device)

    return infilling_results


def main():
    """Main training function."""
    config = TrainingConfig(
        vocab_size=100,  # Small vocab for quick training
        seq_len=16,  # Short sequences
        hidden_size=64,  # Small model
        num_layers=2,  # Few layers
        batch_size=8,  # Small batches
        num_epochs=3,  # Quick training
        timesteps=20,  # Few diffusion steps
    )

    print("🚀 Starting SEDD Small-Scale Training")
    print("=" * 50)
    print(f"Config: {config}")
    print()

    try:
        # Run training comparison
        results = run_training_comparison(config)

        print("\n📊 Training Results Summary:")
        print(f"Baseline final train loss: {results['baseline']['train_losses'][-1]:.4f}")
        print(f"SEDD final train loss:     {results['sedd']['train_losses'][-1]:.4f}")
        print(f"Baseline final val loss:   {results['baseline']['val_losses'][-1]:.4f}")
        print(f"SEDD final val loss:       {results['sedd']['val_losses'][-1]:.4f}")

        avg_baseline_time = np.mean(results["timing"]["baseline"])
        avg_sedd_time = np.mean(results["timing"]["sedd"])
        print(
            f"Average training time - Baseline: {avg_baseline_time:.2f}s, SEDD: {avg_sedd_time:.2f}s"
        )

        print(f"Generation diversity: {results['generation']['sedd_diversity']:.3f}")

        print("\n🎉 Small-scale training completed successfully!")
        print("✅ SEDD implementation is working and training")

    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback

        traceback.print_exc()
        exit(1)


if __name__ == "__main__":
    main()
