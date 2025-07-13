#!/usr/bin/env python3
"""
Local training script for SEDD model - for testing without Ray.
"""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.data.text_dataset import TextDataset
from src.model.discrete_diffusion import DiscreteDiffusionModel
from src.training.trainer import DiscreteDiffusionTrainer

# Set up logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train SEDD Model Locally")

    # Basic arguments
    parser.add_argument(
        "--data-path", type=str, default="./data/sample.txt", help="Path to training data"
    )
    parser.add_argument(
        "--checkpoint-dir", type=str, default="./checkpoints", help="Directory to save checkpoints"
    )
    parser.add_argument("--experiment-name", type=str, default=None, help="Experiment name")

    # Model arguments
    parser.add_argument("--vocab-size", type=int, default=50257, help="Vocabulary size")
    parser.add_argument("--hidden-dim", type=int, default=768, help="Hidden dimension")
    parser.add_argument("--num-layers", type=int, default=12, help="Number of transformer layers")
    parser.add_argument("--num-heads", type=int, default=12, help="Number of attention heads")
    parser.add_argument("--max-seq-length", type=int, default=1024, help="Maximum sequence length")
    parser.add_argument(
        "--num-timesteps", type=int, default=1000, help="Number of diffusion timesteps"
    )

    # Training arguments
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--num-epochs", type=int, default=1, help="Number of epochs")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--warmup-steps", type=int, default=100, help="Warmup steps")
    parser.add_argument("--checkpoint-freq", type=int, default=1000, help="Checkpoint frequency")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use",
    )

    args = parser.parse_args()

    # Create experiment name
    if args.experiment_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.experiment_name = f"sedd_local_{timestamp}"

    # Create directories
    checkpoint_dir = Path(args.checkpoint_dir) / args.experiment_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Starting local training")
    logger.info(f"Experiment: {args.experiment_name}")
    logger.info(f"Device: {args.device}")
    logger.info(f"Checkpoint directory: {checkpoint_dir}")

    # Create model
    model = DiscreteDiffusionModel(
        vocab_size=args.vocab_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        max_seq_length=args.max_seq_length,
        dropout=0.1,
        num_timesteps=args.num_timesteps,
    ).to(args.device)

    logger.info(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")

    # Create sample data if needed
    if not Path(args.data_path).exists():
        logger.info(f"Creating sample data at {args.data_path}")
        Path(args.data_path).parent.mkdir(parents=True, exist_ok=True)
        with open(args.data_path, "w") as f:
            f.write("This is a sample text for testing the SEDD model.\n" * 1000)

    # Create dataset
    dataset = TextDataset(
        data_path=args.data_path,
        max_length=args.max_seq_length,
        tokenizer_name="gpt2",
    )

    logger.info(f"Dataset created with {len(dataset)} samples")

    # Create data loader
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Start with 0 for debugging
        pin_memory=True if args.device == "cuda" else False,
    )

    # Create trainer
    trainer = DiscreteDiffusionTrainer(
        model=model,
        device=args.device,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        use_ema=True,
        ema_decay=0.999,
    )

    # Training loop
    global_step = 0
    best_loss = float("inf")

    for epoch in range(args.num_epochs):
        epoch_loss = 0
        num_batches = 0

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.num_epochs}")

        for batch in progress_bar:
            loss = trainer.train_step(batch)
            epoch_loss += loss
            num_batches += 1
            global_step += 1

            # Update progress bar
            avg_loss = epoch_loss / num_batches
            progress_bar.set_postfix(
                {
                    "loss": f"{loss:.4f}",
                    "avg_loss": f"{avg_loss:.4f}",
                    "lr": f"{trainer.get_learning_rate():.2e}",
                }
            )

            # Log metrics
            if global_step % 100 == 0:
                logger.info(f"Step {global_step}: loss={loss:.4f}, avg_loss={avg_loss:.4f}")

            # Save checkpoint
            if global_step % args.checkpoint_freq == 0:
                checkpoint_path = checkpoint_dir / f"checkpoint_{global_step}.pt"
                trainer.save_checkpoint(checkpoint_path)
                logger.info(f"Saved checkpoint to {checkpoint_path}")

                # Save best model
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best_path = checkpoint_dir / "best_model.pt"
                    trainer.save_checkpoint(best_path)
                    logger.info(f"Saved best model with loss {best_loss:.4f}")

    # Final save
    final_path = checkpoint_dir / "final_model.pt"
    trainer.save_checkpoint(final_path)
    logger.info(f"Training complete! Final model saved to {final_path}")

    # Print summary
    print("\n" + "=" * 50)
    print(f"Training Summary")
    print("=" * 50)
    print(f"Experiment: {args.experiment_name}")
    print(f"Total steps: {global_step}")
    print(f"Final loss: {epoch_loss/num_batches:.4f}")
    print(f"Best loss: {best_loss:.4f}")
    print(f"Checkpoints: {checkpoint_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()
