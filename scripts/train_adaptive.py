#!/usr/bin/env python3
"""
Adaptive Training Script for SEDD Model
Implements dynamic learning rate adjustment to reach target perplexity
Based on insights from SEDD, SmolLM3, and LLaDA papers
"""

import argparse
import logging
import os
from datetime import datetime
from typing import Dict, Optional, Tuple

import mlflow
import numpy as np
import torch

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class AdaptiveTrainingScheduler:
    """
    Manages adaptive learning rate and training dynamics based on perplexity
    """

    def __init__(
        self,
        target_perplexity: float,
        initial_lr: float = 4e-4,
        patience: int = 100,
        perplexity_window: int = 50,
    ):
        self.target_perplexity = target_perplexity
        self.initial_lr = initial_lr
        self.patience = patience
        self.perplexity_window = perplexity_window

        # State tracking
        self.perplexity_history = []
        self.best_perplexity = float("inf")
        self.steps_without_improvement = 0
        self.current_phase = "foundation"  # foundation -> refinement -> specialization

    def get_adaptive_lr(self, step: int, current_perplexity: float, total_steps: int) -> float:
        """
        Adaptive learning rate based on:
        1. Current perplexity vs target
        2. Training phase
        3. Rate of improvement
        """

        # Track perplexity
        self.perplexity_history.append(current_perplexity)

        # Update best perplexity
        if current_perplexity < self.best_perplexity:
            self.best_perplexity = current_perplexity
            self.steps_without_improvement = 0
        else:
            self.steps_without_improvement += 1

        # Determine training phase
        progress = step / total_steps
        if progress < 0.4:
            self.current_phase = "foundation"
        elif progress < 0.8:
            self.current_phase = "refinement"
        else:
            self.current_phase = "specialization"

        # Base learning rate schedule (from SmolLM3/LLaDA)
        if step < 2000:  # Warmup
            base_lr = self.initial_lr * (step / 2000)
        elif self.current_phase == "foundation":
            base_lr = self.initial_lr
        elif self.current_phase == "refinement":
            base_lr = self.initial_lr * 0.25
        else:  # specialization
            base_lr = self.initial_lr * 0.025

        # Adaptive adjustment based on perplexity gap
        perplexity_ratio = current_perplexity / self.target_perplexity

        if perplexity_ratio > 2.0:
            # Far from target - aggressive learning
            lr_multiplier = 1.5
        elif perplexity_ratio > 1.5:
            # Getting closer - standard learning
            lr_multiplier = 1.0
        elif perplexity_ratio > 1.1:
            # Close to target - careful learning
            lr_multiplier = 0.5
        else:
            # At or below target - fine-tuning
            lr_multiplier = 0.1

        # Check if we're plateauing
        if len(self.perplexity_history) >= self.perplexity_window:
            recent_perplexities = self.perplexity_history[-self.perplexity_window :]
            perplexity_std = np.std(recent_perplexities)

            if perplexity_std < 0.1:  # Plateau detected
                logger.info(f"Plateau detected (std={perplexity_std:.4f}), increasing LR")
                lr_multiplier *= 2.0

        final_lr = base_lr * lr_multiplier

        # Log adaptive decisions
        if step % 100 == 0:
            logger.info(
                f"Step {step}: Phase={self.current_phase}, "
                f"Perplexity={current_perplexity:.2f} (target={self.target_perplexity:.2f}), "
                f"LR={final_lr:.2e}"
            )

        return final_lr

    def should_stop_early(self) -> bool:
        """Check if we should stop training early"""
        # Stop if we've been at target for enough steps
        if len(self.perplexity_history) >= self.patience:
            recent_perplexities = self.perplexity_history[-self.patience :]
            if all(p <= self.target_perplexity * 1.05 for p in recent_perplexities):
                logger.info(f"Target perplexity achieved and stable for {self.patience} steps!")
                return True

        # Stop if no improvement for too long
        if self.steps_without_improvement > self.patience * 3:
            logger.warning(f"No improvement for {self.steps_without_improvement} steps, stopping")
            return True

        return False

    def get_sampling_temperature(self) -> float:
        """Adaptive sampling temperature based on training phase"""
        if self.current_phase == "foundation":
            return 1.0
        elif self.current_phase == "refinement":
            return 0.9
        else:  # specialization
            return 0.8


class AdaptiveStepSizeScheduler:
    """
    Manages adaptive step sizes for diffusion sampling during training
    Based on SEDD paper recommendations
    """

    def __init__(self):
        self.min_step = 0.005
        self.max_step = 0.15

    def get_step_size(self, t: float, training_phase: str) -> float:
        """
        Get adaptive step size based on:
        1. Current timestep t
        2. Training phase
        """
        # Base step size (from SEDD implementation)
        base_step = min(self.max_step, t / 8.0)

        # Phase-based adjustment
        if training_phase == "foundation":
            # Larger steps for faster exploration
            phase_multiplier = 1.2
        elif training_phase == "refinement":
            # Standard steps
            phase_multiplier = 1.0
        else:  # specialization
            # Smaller steps for precision
            phase_multiplier = 0.8

        # Temperature scaling for stability
        temperature_scale = 1.0 + 0.5 * t

        final_step = max(self.min_step, base_step * phase_multiplier * temperature_scale)

        return final_step

    def get_adaptive_schedule(self, num_steps: int) -> np.ndarray:
        """
        Create adaptive timestep schedule focusing on difficult middle steps
        """
        # Base cosine schedule
        steps = np.arange(num_steps + 1)
        schedule = np.cos(0.5 * np.pi * steps / num_steps)

        # Sigmoid adjustment to slow down in middle
        sigmoid = 1 / (1 + np.exp(-10 * (steps / num_steps - 0.5)))
        adjusted = schedule * (1 - 0.3 * sigmoid)

        # Normalize to [0, 1]
        adjusted = (adjusted - adjusted.min()) / (adjusted.max() - adjusted.min())

        return adjusted


def train_adaptive(args):
    """Main adaptive training loop"""

    # Initialize MLflow
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://<gpu-host>:30500"))
    mlflow.set_experiment("adaptive-sedd-training")

    with mlflow.start_run(run_name=f"adaptive_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        # Log parameters
        mlflow.log_params(
            {
                "target_perplexity": args.target_perplexity,
                "initial_lr": args.initial_lr,
                "patience": args.patience,
                "max_steps": args.max_steps,
            }
        )

        # Initialize schedulers
        lr_scheduler = AdaptiveTrainingScheduler(
            target_perplexity=args.target_perplexity,
            initial_lr=args.initial_lr,
            patience=args.patience,
        )

        step_scheduler = AdaptiveStepSizeScheduler()

        # Training loop simulation (replace with actual model training)
        current_perplexity = 100.0  # Starting perplexity

        for step in range(args.max_steps):
            # Simulate perplexity improvement (replace with actual training)
            improvement_rate = 0.98 if step < 1000 else 0.995
            current_perplexity *= improvement_rate
            current_perplexity += np.random.normal(0, 0.5)  # Add noise

            # Get adaptive learning rate
            lr = lr_scheduler.get_adaptive_lr(step, current_perplexity, args.max_steps)

            # Get adaptive step size for sampling
            t = 1.0 - (step / args.max_steps)  # Reverse time
            step_size = step_scheduler.get_step_size(t, lr_scheduler.current_phase)

            # Log metrics
            if step % 10 == 0:
                mlflow.log_metrics(
                    {
                        "perplexity": current_perplexity,
                        "learning_rate": lr,
                        "step_size": step_size,
                        "target_ratio": current_perplexity / args.target_perplexity,
                    },
                    step=step,
                )

            # Check early stopping
            if lr_scheduler.should_stop_early():
                logger.info(f"Early stopping at step {step}")
                break

            # Save checkpoint if best
            if current_perplexity < lr_scheduler.best_perplexity * 0.99:
                if args.checkpoint_best:
                    logger.info(f"New best perplexity: {current_perplexity:.2f}, saving checkpoint")
                    # Save checkpoint logic here
                    mlflow.log_metric("best_perplexity", current_perplexity)

        # Final summary
        logger.info(f"Training completed. Final perplexity: {current_perplexity:.2f}")
        logger.info(f"Best perplexity: {lr_scheduler.best_perplexity:.2f}")
        logger.info(f"Target achieved: {lr_scheduler.best_perplexity <= args.target_perplexity}")


def main():
    parser = argparse.ArgumentParser(description="Adaptive training for SEDD model")
    parser.add_argument(
        "--target-perplexity", type=float, default=15.0, help="Target perplexity to achieve"
    )
    parser.add_argument("--initial-lr", type=float, default=4e-4, help="Initial learning rate")
    parser.add_argument("--patience", type=int, default=100, help="Steps to wait for improvement")
    parser.add_argument("--max-steps", type=int, default=10000, help="Maximum training steps")
    parser.add_argument(
        "--checkpoint-best", action="store_true", help="Save checkpoint on best perplexity"
    )
    parser.add_argument(
        "--adaptive-sampling", action="store_true", help="Use adaptive step sizes for sampling"
    )

    args = parser.parse_args()

    # Run adaptive training
    train_adaptive(args)


if __name__ == "__main__":
    main()
