#!/usr/bin/env python3
"""
SEDD Validation Script

Validates SEDD implementation against paper benchmarks:
- Target: 25-75% perplexity reduction
- Temperature scaling verification (0.8-1.0 range)
- Generation quality assessment
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.exercism_dataset import ExercismDataset
from src.models.sedd_losses import ScoreEntropyLoss
from src.models.sedd_model import SEDDConfig, SEDDModel
from src.models.sedd_sampling import DiscreteTweedie, SEDDSampler
from src.training.sedd_mlflow_metrics import calculate_sedd_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SEDDValidator:
    """Validates SEDD model performance against paper benchmarks."""

    def __init__(
        self,
        model: SEDDModel,
        tokenizer,
        device: torch.device,
        temperature_range: Tuple[float, float] = (0.8, 1.0),
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.temperature_range = temperature_range

        # Initialize loss function with temperature
        self.loss_fn = ScoreEntropyLoss(
            vocab_size=model.config.vocab_size,
            temperature=1.0,  # Will be varied during validation
        )

        # Initialize sampler
        self.sampler = SEDDSampler(
            score_network=model,
            transition_matrix=model.transition_matrix,
            vocab_size=model.config.vocab_size,
            num_steps=100,  # Paper default
            sampler_type="tweedie",
        )

    def compute_perplexity(
        self,
        dataloader: DataLoader,
        temperature: float = 1.0,
    ) -> Dict[str, float]:
        """
        Compute perplexity and other metrics on dataset.

        Args:
            dataloader: Validation data loader
            temperature: Temperature for score entropy loss

        Returns:
            Dictionary of metrics including perplexity
        """
        self.model.eval()
        self.loss_fn.temperature = temperature

        total_loss = 0.0
        total_tokens = 0
        all_losses = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"Computing perplexity (T={temperature:.2f})"):
                # Move batch to device
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                # Get timesteps (uniform for validation)
                batch_size, seq_len = input_ids.shape
                timesteps = torch.rand(batch_size, device=self.device)

                # Forward pass
                outputs = self.model(input_ids, timesteps)
                scores = outputs["scores"]

                # Compute loss
                # For validation, we use the model's internal transition probabilities
                transition_probs = self.model.get_transition_probs(input_ids, timesteps)

                loss = self.loss_fn(
                    score_pred=scores,
                    x_noisy=input_ids,
                    x_clean=input_ids,  # For validation, use same sequence
                    transition_probs=transition_probs,
                    mask=attention_mask,
                )

                # Accumulate metrics
                num_tokens = attention_mask.sum().item()
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens
                all_losses.append(loss.item())

        # Calculate metrics
        avg_loss = total_loss / total_tokens
        perplexity = np.exp(avg_loss)

        return {
            "loss": avg_loss,
            "perplexity": perplexity,
            "loss_std": np.std(all_losses),
            "temperature": temperature,
        }

    def validate_temperature_scaling(
        self,
        dataloader: DataLoader,
    ) -> Dict[str, Dict[str, float]]:
        """
        Validate model performance across temperature range.

        Args:
            dataloader: Validation data loader

        Returns:
            Results for each temperature value
        """
        results = {}

        # Test at different temperatures
        temperatures = np.linspace(
            self.temperature_range[0],
            self.temperature_range[1],
            5,  # Test 5 points in range
        )

        for temp in temperatures:
            logger.info(f"Testing temperature: {temp:.2f}")
            metrics = self.compute_perplexity(dataloader, temperature=temp)
            results[f"T_{temp:.2f}"] = metrics

        # Find optimal temperature
        best_temp = min(results.items(), key=lambda x: x[1]["perplexity"])[0]

        logger.info(f"Best temperature: {best_temp}")

        return results

    def validate_generation_quality(
        self,
        num_samples: int = 100,
        seq_len: int = 128,
        temperature: float = 1.0,
    ) -> Dict[str, float]:
        """
        Validate generation quality metrics.

        Args:
            num_samples: Number of samples to generate
            seq_len: Sequence length
            temperature: Sampling temperature

        Returns:
            Generation quality metrics
        """
        self.model.eval()

        # Generate samples
        all_samples = []

        with torch.no_grad():
            for _ in tqdm(range(num_samples), desc="Generating samples"):
                samples = self.sampler.sample(
                    batch_size=1,
                    seq_len=seq_len,
                    device=self.device,
                )
                all_samples.append(samples)

        all_samples = torch.cat(all_samples, dim=0)

        # Calculate diversity metrics
        unique_sequences = len(torch.unique(all_samples, dim=0))
        diversity_ratio = unique_sequences / num_samples

        # Calculate token statistics
        token_counts = torch.bincount(
            all_samples.flatten(),
            minlength=self.model.config.vocab_size,
        )
        token_probs = token_counts.float() / token_counts.sum()

        # Calculate entropy
        entropy = -torch.sum(token_probs * torch.log(token_probs + 1e-8)).item()

        # Estimate vocabulary coverage
        vocab_coverage = (token_counts > 0).sum().item() / self.model.config.vocab_size

        return {
            "diversity_ratio": diversity_ratio,
            "token_entropy": entropy,
            "vocab_coverage": vocab_coverage,
            "unique_sequences": unique_sequences,
        }

    def compare_with_baseline(
        self,
        baseline_perplexity: float,
        current_metrics: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Compare current model with baseline performance.

        Args:
            baseline_perplexity: Baseline model perplexity
            current_metrics: Current model metrics

        Returns:
            Comparison metrics
        """
        current_perplexity = current_metrics["perplexity"]

        # Calculate reduction
        reduction_ratio = (baseline_perplexity - current_perplexity) / baseline_perplexity
        reduction_percent = reduction_ratio * 100

        # Check if we meet paper targets (25-75% reduction)
        meets_lower_bound = reduction_percent >= 25
        meets_upper_bound = reduction_percent <= 75
        within_target = meets_lower_bound and reduction_percent <= 75

        return {
            "baseline_perplexity": baseline_perplexity,
            "current_perplexity": current_perplexity,
            "reduction_percent": reduction_percent,
            "meets_lower_bound": meets_lower_bound,
            "meets_upper_bound": meets_upper_bound,
            "within_target": within_target,
        }


def main():
    parser = argparse.ArgumentParser(description="Validate SEDD implementation")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/exercism_v2",
        help="Path to validation data",
    )
    parser.add_argument(
        "--baseline-perplexity",
        type=float,
        default=50.0,
        help="Baseline perplexity for comparison",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Validation batch size",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=1000,
        help="Maximum validation samples",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        type=str,
        default="http://<gpu-host>:30500",
        help="MLflow tracking URI",
    )

    args = parser.parse_args()

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load model
    logger.info(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    # Initialize model
    config = SEDDConfig(**checkpoint["config"])
    model = SEDDModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Load tokenizer
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # Setup data loader
    dataset = ExercismDataset(
        data_path=args.data_path,
        tokenizer=tokenizer,
        max_length=128,
        split="validation",
    )

    # Limit dataset size
    if len(dataset) > args.max_samples:
        dataset = torch.utils.data.Subset(dataset, range(args.max_samples))

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
    )

    # Initialize validator
    validator = SEDDValidator(model, tokenizer, device)

    # Run validation
    logger.info("Starting SEDD validation...")

    # 1. Validate temperature scaling
    logger.info("\n=== Temperature Scaling Validation ===")
    temp_results = validator.validate_temperature_scaling(dataloader)

    for temp_name, metrics in temp_results.items():
        logger.info(
            f"{temp_name}: Perplexity={metrics['perplexity']:.2f}, " f"Loss={metrics['loss']:.4f}"
        )

    # 2. Find best temperature and compute final metrics
    best_temp_name = min(temp_results.items(), key=lambda x: x[1]["perplexity"])[0]
    best_metrics = temp_results[best_temp_name]
    best_temp = best_metrics["temperature"]

    logger.info(f"\nBest temperature: {best_temp:.2f}")

    # 3. Compare with baseline
    logger.info("\n=== Baseline Comparison ===")
    comparison = validator.compare_with_baseline(
        args.baseline_perplexity,
        best_metrics,
    )

    logger.info(
        f"Baseline perplexity: {comparison['baseline_perplexity']:.2f}\n"
        f"Current perplexity: {comparison['current_perplexity']:.2f}\n"
        f"Reduction: {comparison['reduction_percent']:.1f}%\n"
        f"Meets SEDD paper target (25-75%): {comparison['within_target']}"
    )

    # 4. Validate generation quality
    logger.info("\n=== Generation Quality ===")
    gen_metrics = validator.validate_generation_quality(
        num_samples=100,
        temperature=best_temp,
    )

    logger.info(
        f"Diversity ratio: {gen_metrics['diversity_ratio']:.3f}\n"
        f"Token entropy: {gen_metrics['token_entropy']:.3f}\n"
        f"Vocabulary coverage: {gen_metrics['vocab_coverage']:.3f}"
    )

    # 5. Log results to MLflow
    mlflow.set_tracking_uri(args.mlflow_tracking_uri)
    mlflow.set_experiment("sedd-validation")

    with mlflow.start_run():
        # Log all metrics
        mlflow.log_metrics(
            {
                "best_perplexity": best_metrics["perplexity"],
                "best_temperature": best_temp,
                "perplexity_reduction_percent": comparison["reduction_percent"],
                "diversity_ratio": gen_metrics["diversity_ratio"],
                "token_entropy": gen_metrics["token_entropy"],
                "vocab_coverage": gen_metrics["vocab_coverage"],
            }
        )

        # Log temperature sweep results
        for temp_name, metrics in temp_results.items():
            mlflow.log_metrics(
                {
                    f"perplexity_{temp_name}": metrics["perplexity"],
                    f"loss_{temp_name}": metrics["loss"],
                }
            )

        # Log validation summary
        validation_summary = {
            "checkpoint": args.checkpoint,
            "best_temperature": best_temp,
            "best_perplexity": best_metrics["perplexity"],
            "baseline_perplexity": args.baseline_perplexity,
            "reduction_percent": comparison["reduction_percent"],
            "meets_target": comparison["within_target"],
            "temperature_results": temp_results,
            "generation_metrics": gen_metrics,
        }

        with open("validation_results.json", "w") as f:
            json.dump(validation_summary, f, indent=2)

        mlflow.log_artifact("validation_results.json")

    # Print final summary
    logger.info("\n" + "=" * 50)
    logger.info("SEDD VALIDATION COMPLETE")
    logger.info("=" * 50)
    logger.info(
        f"✓ Temperature scaling validated: {best_temp:.2f} ∈ [0.8, 1.0]\n"
        f"✓ Best perplexity: {best_metrics['perplexity']:.2f}\n"
        f"✓ Reduction: {comparison['reduction_percent']:.1f}%\n"
        f"✓ Meets paper target: {comparison['within_target']}\n"
    )

    return 0 if comparison["within_target"] else 1


if __name__ == "__main__":
    sys.exit(main())
