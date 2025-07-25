#!/usr/bin/env python3
"""
ByteDance Pre-trained Model Average (PMA) - Correct Implementation

Based on: https://arxiv.org/html/2505.12082v1

Key insights:
1. Averages checkpoints from THE SAME training trajectory
2. Not about parallel workers - it's about temporal checkpoints
3. Merges ~10 checkpoints at intervals based on model size
4. Uses Simple Moving Average (SMA) as default
5. Helps simulate annealing without learning rate decay
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlflow
import numpy as np
import torch
import torch.nn as nn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PMAConfig:
    """Configuration for Pre-trained Model Average"""

    # Model size in parameters (for determining intervals)
    model_size: int

    # Total training tokens
    total_tokens: int

    # Number of checkpoints to merge (paper suggests ~10)
    num_checkpoints_to_merge: int = 10

    # Averaging method: 'sma', 'wma', 'ema'
    averaging_method: str = "sma"

    # For WMA: weights for checkpoints (recent to old)
    wma_weights: Optional[List[float]] = None

    # For EMA: decay factor
    ema_decay: float = 0.9

    # When to start collecting checkpoints (fraction of training)
    start_fraction: float = 0.3  # Start after 30% of training (stable phase)

    # When to perform the merge (fraction of training)
    merge_fraction: float = 0.8  # Merge at 80% of training

    def get_checkpoint_interval_tokens(self) -> int:
        """Calculate checkpoint interval based on model size (from paper)"""
        if self.model_size >= 7e9:  # 7B+ models
            return int(4e9)  # 4B tokens
        elif self.model_size >= 1e9:  # 1B+ models
            return int(8e9)  # 8B tokens
        else:  # Smaller models
            return int(2e9)  # 2B tokens

    def get_checkpoint_interval_steps(self, tokens_per_step: int) -> int:
        """Convert token interval to steps"""
        token_interval = self.get_checkpoint_interval_tokens()
        return token_interval // tokens_per_step


class PMAHandler:
    """Handles Pre-trained Model Average during training"""

    def __init__(self, config: PMAConfig, checkpoint_dir: str = "./checkpoints"):
        self.config = config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)

        # Track checkpoints
        self.checkpoint_paths: List[Path] = []
        self.checkpoint_steps: List[int] = []
        self.checkpoint_metrics: List[Dict] = []

        # Calculate intervals
        self.tokens_per_step = 1024  # Example: batch_size * seq_length
        self.checkpoint_interval = self.config.get_checkpoint_interval_steps(self.tokens_per_step)

        logger.info(f"PMA Config: {self.config}")
        logger.info(f"Checkpoint interval: {self.checkpoint_interval} steps")

    def should_save_checkpoint(self, current_step: int, total_steps: int) -> bool:
        """Determine if we should save a checkpoint at this step"""
        # Check if we're in the stable training phase
        current_fraction = current_step / total_steps
        if current_fraction < self.config.start_fraction:
            return False

        # Check if we've reached the merge point
        if current_fraction >= self.config.merge_fraction:
            return False

        # Check interval
        if current_step % self.checkpoint_interval == 0:
            # Don't save too many checkpoints
            if len(self.checkpoint_paths) < self.config.num_checkpoints_to_merge:
                return True

        return False

    def save_checkpoint(
        self, model: nn.Module, optimizer, step: int, metrics: Dict
    ) -> Optional[Path]:
        """Save a checkpoint for later averaging"""
        checkpoint_path = self.checkpoint_dir / f"checkpoint_step_{step}.pt"

        checkpoint = {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        }

        torch.save(checkpoint, checkpoint_path)

        # Track checkpoint
        self.checkpoint_paths.append(checkpoint_path)
        self.checkpoint_steps.append(step)
        self.checkpoint_metrics.append(metrics)

        logger.info(
            f"Saved checkpoint at step {step} ({len(self.checkpoint_paths)}/{self.config.num_checkpoints_to_merge})"
        )

        return checkpoint_path

    def should_perform_merge(self, current_step: int, total_steps: int) -> bool:
        """Check if it's time to merge checkpoints"""
        current_fraction = current_step / total_steps

        # Have we reached the merge point?
        if current_fraction >= self.config.merge_fraction:
            # Do we have enough checkpoints?
            if len(self.checkpoint_paths) >= self.config.num_checkpoints_to_merge:
                return True

        return False

    def perform_merge(self, model: nn.Module) -> nn.Module:
        """Perform Pre-trained Model Average"""
        logger.info(
            f"Performing PMA with {len(self.checkpoint_paths)} checkpoints using {self.config.averaging_method}"
        )

        # Load all checkpoint states
        state_dicts = []
        for checkpoint_path in self.checkpoint_paths:
            checkpoint = torch.load(checkpoint_path)
            state_dicts.append(checkpoint["model_state_dict"])

        # Calculate weights based on method
        weights = self._calculate_weights(len(state_dicts))

        # Average the model weights
        averaged_state_dict = self._average_state_dicts(state_dicts, weights)

        # Create new model with averaged weights
        averaged_model = type(model)(**model.config.__dict__)  # Assuming model has config
        averaged_model.load_state_dict(averaged_state_dict)

        # Log merging info
        merge_info = {
            "num_checkpoints": len(self.checkpoint_paths),
            "method": self.config.averaging_method,
            "checkpoint_steps": self.checkpoint_steps,
            "weights": weights.tolist() if isinstance(weights, np.ndarray) else weights,
        }

        logger.info(f"PMA merge complete: {merge_info}")

        # Save averaged model
        averaged_checkpoint_path = self.checkpoint_dir / "averaged_model.pt"
        torch.save(
            {
                "model_state_dict": averaged_state_dict,
                "merge_info": merge_info,
                "source_checkpoints": [str(p) for p in self.checkpoint_paths],
            },
            averaged_checkpoint_path,
        )

        return averaged_model

    def _calculate_weights(self, num_checkpoints: int) -> np.ndarray:
        """Calculate weights for averaging based on method"""
        if self.config.averaging_method == "sma":
            # Simple Moving Average - equal weights
            return np.ones(num_checkpoints) / num_checkpoints

        elif self.config.averaging_method == "wma":
            # Weighted Moving Average
            if self.config.wma_weights:
                weights = np.array(self.config.wma_weights[:num_checkpoints])
            else:
                # Default: linear decay (recent checkpoints have higher weight)
                weights = np.linspace(1, 0.5, num_checkpoints)
            return weights / weights.sum()

        elif self.config.averaging_method == "ema":
            # Exponential Moving Average
            decay = self.config.ema_decay
            weights = np.array([decay**i for i in range(num_checkpoints)])
            return weights / weights.sum()

        else:
            raise ValueError(f"Unknown averaging method: {self.config.averaging_method}")

    def _average_state_dicts(self, state_dicts: List[Dict], weights: np.ndarray) -> Dict:
        """Average multiple state dictionaries with given weights"""
        averaged_state_dict = {}

        # Get all keys from first state dict
        for key in state_dicts[0].keys():
            # Stack all tensors for this parameter
            stacked = torch.stack([sd[key] for sd in state_dicts])

            # Apply weighted average
            weights_tensor = torch.tensor(weights, dtype=stacked.dtype, device=stacked.device)
            weights_tensor = weights_tensor.view(-1, *([1] * (stacked.dim() - 1)))

            averaged_state_dict[key] = (stacked * weights_tensor).sum(dim=0)

        return averaged_state_dict


def integrate_pma_into_training_loop(
    model, optimizer, train_dataloader, pma_config: PMAConfig, total_steps: int
):
    """Example of how to integrate PMA into a training loop"""

    pma_handler = PMAHandler(pma_config)

    # Setup MLflow
    mlflow.set_tracking_uri("http://<gpu-host>:30500")
    mlflow.set_experiment("bytedance-pma-correct")

    step = 0
    for epoch in range(num_epochs):
        for batch in train_dataloader:
            # Regular training step
            loss = train_step(model, batch, optimizer)

            # Calculate metrics
            metrics = {
                "loss": loss.item(),
                "perplexity": np.exp(loss.item()),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "step": step,
            }

            # Check if we should save checkpoint for PMA
            if pma_handler.should_save_checkpoint(step, total_steps):
                pma_handler.save_checkpoint(model, optimizer, step, metrics)

            # Check if we should perform merge
            if pma_handler.should_perform_merge(step, total_steps):
                logger.info("🎯 Performing Pre-trained Model Average")

                # Get averaged model
                averaged_model = pma_handler.perform_merge(model)

                # Option 1: Continue training with averaged model
                model = averaged_model

                # Option 2: Use for evaluation only
                eval_metrics = evaluate_model(averaged_model, eval_dataloader)
                mlflow.log_metrics(
                    {
                        "pma_eval_loss": eval_metrics["loss"],
                        "pma_eval_perplexity": eval_metrics["perplexity"],
                    },
                    step=step,
                )

                # Log PMA event
                mlflow.log_metric("pma_merge_performed", 1, step=step)

            # Regular logging
            if step % 100 == 0:
                mlflow.log_metrics(metrics, step=step)

            step += 1


def calculate_model_size(model: nn.Module) -> int:
    """Calculate total number of parameters in model"""
    return sum(p.numel() for p in model.parameters())


# Example usage
if __name__ == "__main__":
    # Example: 1.3B parameter model training on 100B tokens
    model_size = 1.3e9
    total_tokens = 100e9
    batch_size = 512
    seq_length = 2048
    tokens_per_step = batch_size * seq_length
    total_steps = int(total_tokens / tokens_per_step)

    pma_config = PMAConfig(
        model_size=model_size,
        total_tokens=total_tokens,
        num_checkpoints_to_merge=10,
        averaging_method="sma",  # Simple moving average as in paper
        start_fraction=0.3,  # Start saving after 30% training
        merge_fraction=0.8,  # Merge at 80% for final stretch
    )

    logger.info(f"Training for {total_steps} steps")
    logger.info(
        f"Will save checkpoints every {pma_config.get_checkpoint_interval_steps(tokens_per_step)} steps"
    )
    logger.info(f"Will merge at step {int(total_steps * pma_config.merge_fraction)}")
