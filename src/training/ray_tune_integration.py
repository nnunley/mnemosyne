"""
Ray Tune Integration for Mnemosyne

Integrates our comprehensive hyperparameter system with Ray Tune for
distributed hyperparameter optimization. Supports all Mnemosyne features:
- Memory systems (Phase 2)
- Efficiency optimizations (Phase 3)
- Complete MLflow integration
- Distributed training across Ray cluster
"""

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

# Ray imports
import ray
import torch
import torch.nn as nn
from ray import train, tune
from ray.air import RunConfig
from ray.train import Checkpoint, ScalingConfig
from ray.tune.schedulers import ASHAScheduler, PopulationBasedTraining
from ray.tune.search.hyperopt import HyperOptSearch
from ray.tune.search.optuna import OptunaSearch

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config.hyperparameters import (
    MnemosyneHyperparams,
    get_baseline_hyperparams,
    get_efficiency_hyperparams,
    get_full_hyperparams,
    get_memory_hyperparams,
)
from src.models.mnemosyne_model import MnemosyneConfig, MnemosyneWithDiffusion
from src.tracking.mlflow_enhanced import MnemosyneMLflowTracker


class RayTuneMnemosyneTrainer:
    """Ray Tune compatible trainer for Mnemosyne models."""

    def __init__(self, base_hyperparams: MnemosyneHyperparams):
        self.base_hyperparams = base_hyperparams

    def create_model_from_tune_config(self, tune_config: Dict[str, Any]) -> MnemosyneWithDiffusion:
        """Create Mnemosyne model from Ray Tune configuration."""
        # Start with base hyperparameters
        hyperparams = MnemosyneHyperparams()
        hyperparams_dict = self.base_hyperparams.to_dict()

        # Override with tune parameters
        for key, value in tune_config.items():
            category, param = key.split(".", 1) if "." in key else ("training", key)
            if category in hyperparams_dict and param in hyperparams_dict[category]:
                hyperparams_dict[category][param] = value

        # Create model config
        model_config = MnemosyneConfig(
            vocab_size=hyperparams_dict["model"]["vocab_size"],
            d_model=hyperparams_dict["model"]["d_model"],
            n_heads=hyperparams_dict["model"]["n_heads"],
            n_layers=hyperparams_dict["model"]["n_layers"],
            d_ff=hyperparams_dict["model"]["d_ff"],
            max_seq_len=hyperparams_dict["model"]["max_seq_len"],
            dropout=hyperparams_dict["model"]["dropout"],
            use_memory=hyperparams_dict["memory"]["use_memory"],
            use_mla=hyperparams_dict["efficiency"]["use_mla"],
            use_moe=hyperparams_dict["efficiency"]["use_moe"],
        )

        # Set up memory layers if enabled
        if model_config.use_memory:
            model_config.memory_layers = hyperparams_dict["memory"]["memory_layers"]

        # Set up efficient layers if enabled
        if model_config.use_mla or model_config.use_moe:
            model_config.efficient_layers = hyperparams_dict["efficiency"]["efficient_layers"]

        # Create model
        model = MnemosyneWithDiffusion(model_config)
        return model, hyperparams_dict

    def train_function(self, config: Dict[str, Any]):
        """Ray Tune training function."""
        # Set up device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Create model
        model, hyperparams_dict = self.create_model_from_tune_config(config)
        model = model.to(device)

        # Create optimizer
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.get("training.learning_rate", 3e-4),
            weight_decay=config.get("training.weight_decay", 0.1),
            betas=(config.get("training.beta1", 0.9), config.get("training.beta2", 0.95)),
        )

        # Setup MLflow tracking (if available)
        try:
            hyperparams = MnemosyneHyperparams()
            hyperparams.__dict__.update(hyperparams_dict)
            tracker = MnemosyneMLflowTracker(
                experiment_name="ray_tune_mnemosyne",
                run_name=f"trial_{train.get_context().get_trial_id()}",
            )
            tracker.start_run(hyperparams, model)
            use_mlflow = True
        except Exception as e:
            print(f"MLflow not available: {e}")
            use_mlflow = False

        # Create dummy data for training
        batch_size = config.get("training.batch_size", 16)
        seq_len = config.get("data.max_length", 128)
        vocab_size = config.get("model.vocab_size", 1000)

        # Training loop
        num_epochs = config.get("training.epochs", 5)
        steps_per_epoch = 50  # Small for hyperparameter search

        best_loss = float("inf")

        for epoch in range(num_epochs):
            model.train()
            epoch_losses = []

            for step in range(steps_per_epoch):
                # Generate dummy batch
                input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
                timesteps = torch.randint(0, 100, (batch_size,), device=device)

                # Forward pass
                optimizer.zero_grad()
                outputs = model(input_ids, timesteps=timesteps, labels=input_ids)
                loss = outputs["loss"]

                # Add auxiliary losses if present
                if "moe_load_balancing_loss" in outputs:
                    loss = loss + outputs["moe_load_balancing_loss"]

                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                epoch_losses.append(loss.item())

            # Calculate metrics
            avg_loss = np.mean(epoch_losses)
            best_loss = min(best_loss, avg_loss)

            # Report to Ray Tune
            metrics = {"loss": avg_loss, "best_loss": best_loss, "epoch": epoch}

            # Add efficiency metrics
            if "moe_load_balancing_loss" in outputs:
                metrics["moe_load_balancing_loss"] = outputs["moe_load_balancing_loss"].item()

            # Add parameter count
            metrics["total_parameters"] = sum(p.numel() for p in model.parameters())

            # Log to MLflow if available
            if use_mlflow:
                tracker.log_training_metrics(metrics, epoch * steps_per_epoch)

            # Report to Ray Tune
            train.report(metrics)

            # Early stopping
            if avg_loss < 1.0:  # Good enough for hyperparameter search
                break

        # End MLflow run
        if use_mlflow:
            tracker.end_run()


def create_tune_search_space(
    search_type: str = "comprehensive",
    include_architecture: bool = True,
    include_training: bool = True,
    include_efficiency: bool = True,
) -> Dict[str, Any]:
    """Create Ray Tune search space for Mnemosyne hyperparameters."""

    search_space = {}

    # Architecture parameters
    if include_architecture:
        if search_type == "comprehensive":
            search_space.update(
                {
                    "model.d_model": tune.choice([512, 768, 1024]),
                    "model.n_heads": tune.choice([8, 12, 16]),
                    "model.n_layers": tune.choice([6, 12, 18]),
                    "model.dropout": tune.uniform(0.0, 0.3),
                }
            )
        else:  # focused search
            search_space.update(
                {
                    "model.d_model": tune.choice([512, 768]),
                    "model.n_heads": tune.choice([8, 12]),
                    "model.dropout": tune.uniform(0.05, 0.15),
                }
            )

    # Training parameters
    if include_training:
        search_space.update(
            {
                "training.learning_rate": tune.loguniform(1e-5, 1e-3),
                "training.batch_size": tune.choice([8, 16, 32]),
                "training.weight_decay": tune.uniform(0.01, 0.3),
                "training.beta1": tune.uniform(0.85, 0.95),
                "training.beta2": tune.uniform(0.9, 0.999),
            }
        )

    # Efficiency parameters
    if include_efficiency:
        search_space.update(
            {
                "efficiency.use_mla": tune.choice([True, False]),
                "efficiency.use_moe": tune.choice([True, False]),
                "efficiency.moe_n_experts": tune.choice([4, 8, 16]),
                "efficiency.moe_top_k": tune.choice([1, 2, 3]),
            }
        )

    # Memory parameters
    search_space.update(
        {
            "memory.use_memory": tune.choice([True, False]),
            "memory.memory_decay": tune.uniform(0.9, 0.99),
            "memory.learning_rate_memory": tune.loguniform(1e-4, 1e-2),
        }
    )

    # Diffusion parameters
    search_space.update(
        {
            "diffusion.temperature": tune.uniform(0.8, 1.2),
            "diffusion.score_entropy_weight": tune.uniform(0.5, 2.0),
        }
    )

    return search_space


def run_hyperparameter_optimization(
    experiment_name: str = "mnemosyne_hpo",
    num_samples: int = 20,
    max_epochs: int = 10,
    gpus_per_trial: float = 0.5,
    cpus_per_trial: int = 2,
    search_algorithm: str = "optuna",  # optuna, hyperopt, random
    scheduler: str = "asha",  # asha, pbt, fifo
    base_config: str = "efficiency",  # baseline, memory, efficiency, full
    ray_address: Optional[str] = None,
) -> tune.ResultGrid:
    """Run distributed hyperparameter optimization with Ray Tune."""

    # Initialize Ray
    if ray_address:
        ray.init(address=ray_address)
    else:
        ray.init()

    print(f"🔬 Starting Mnemosyne Hyperparameter Optimization")
    print(f"Ray Dashboard: {ray.get_dashboard_url()}")

    # Get base configuration
    if base_config == "baseline":
        base_hyperparams = get_baseline_hyperparams()
    elif base_config == "memory":
        base_hyperparams = get_memory_hyperparams()
    elif base_config == "efficiency":
        base_hyperparams = get_efficiency_hyperparams()
    elif base_config == "full":
        base_hyperparams = get_full_hyperparams()
    else:
        raise ValueError(f"Unknown base config: {base_config}")

    # Create trainer
    trainer = RayTuneMnemosyneTrainer(base_hyperparams)

    # Create search space
    search_space = create_tune_search_space()

    # Set up search algorithm
    if search_algorithm == "optuna":
        search_alg = OptunaSearch(metric="loss", mode="min")
    elif search_algorithm == "hyperopt":
        search_alg = HyperOptSearch(metric="loss", mode="min")
    else:
        search_alg = None  # Random search

    # Set up scheduler
    if scheduler == "asha":
        scheduler_obj = ASHAScheduler(
            time_attr="epoch",
            metric="loss",
            mode="min",
            max_t=max_epochs,
            grace_period=2,
            reduction_factor=2,
        )
    elif scheduler == "pbt":
        scheduler_obj = PopulationBasedTraining(
            time_attr="epoch",
            metric="loss",
            mode="min",
            perturbation_interval=3,
            hyperparam_mutations={
                "training.learning_rate": tune.loguniform(1e-5, 1e-3),
                "training.weight_decay": tune.uniform(0.01, 0.3),
            },
        )
    else:
        scheduler_obj = None  # FIFO

    # Configure training
    trainable = tune.with_parameters(trainer.train_function)

    # Run optimization
    tuner = tune.Tuner(
        trainable,
        param_space=search_space,
        tune_config=tune.TuneConfig(
            num_samples=num_samples,
            search_alg=search_alg,
            scheduler=scheduler_obj,
            max_concurrent_trials=4,
        ),
        run_config=RunConfig(
            name=experiment_name,
            storage_path="/tmp/ray_results",
            checkpoint_config=train.CheckpointConfig(checkpoint_frequency=5, num_to_keep=3),
        ),
    )

    # Execute optimization
    results = tuner.fit()

    # Analyze results
    best_result = results.get_best_result(metric="loss", mode="min")

    print("\n🏆 Best Hyperparameters:")
    print("=" * 50)
    for key, value in best_result.config.items():
        print(f"{key}: {value}")

    print(f"\n🎯 Best Loss: {best_result.metrics['loss']:.6f}")
    print(f"📊 Total Trials: {len(results)}")
    print(f"✅ Successful Trials: {len([r for r in results if r.error is None])}")

    # Save best configuration
    best_config_path = Path(f"best_hyperparams_{experiment_name}.yaml")

    # Convert Ray Tune config to Mnemosyne format
    best_hyperparams = base_hyperparams
    best_dict = best_hyperparams.to_dict()

    for key, value in best_result.config.items():
        if "." in key:
            category, param = key.split(".", 1)
            if category in best_dict and param in best_dict[category]:
                best_dict[category][param] = value

    best_hyperparams.save(best_config_path)
    print(f"💾 Best configuration saved to: {best_config_path}")

    ray.shutdown()
    return results


def run_quick_hpo_test():
    """Run a quick hyperparameter optimization test."""
    print("🧪 Running Quick HPO Test")

    # Small search space for testing
    search_space = {
        "training.learning_rate": tune.choice([1e-4, 3e-4, 1e-3]),
        "training.batch_size": tune.choice([8, 16]),
        "model.dropout": tune.choice([0.1, 0.2]),
        "efficiency.use_mla": tune.choice([True, False]),
    }

    base_hyperparams = get_efficiency_hyperparams()
    trainer = RayTuneMnemosyneTrainer(base_hyperparams)

    # Run with minimal resources
    results = tune.run(
        trainer.train_function,
        config=search_space,
        num_samples=4,
        max_concurrent_trials=2,
        resources_per_trial={"cpu": 1, "gpu": 0},
        name="quick_hpo_test",
        storage_path="/tmp/ray_results",
        metric="loss",
        mode="min",
        verbose=1,
    )

    print("✅ Quick HPO test completed!")
    return results


# Preset HPO configurations
def run_learning_rate_optimization():
    """Optimize learning rate and related training parameters."""
    search_space = {
        "training.learning_rate": tune.loguniform(1e-5, 1e-3),
        "training.weight_decay": tune.uniform(0.01, 0.3),
        "training.beta1": tune.uniform(0.85, 0.95),
        "training.beta2": tune.uniform(0.9, 0.999),
        "training.warmup_steps": tune.choice([500, 1000, 2000]),
    }

    return run_hyperparameter_optimization(
        experiment_name="lr_optimization", num_samples=15, search_algorithm="optuna"
    )


def run_architecture_optimization():
    """Optimize model architecture parameters."""
    search_space = {
        "model.d_model": tune.choice([512, 768, 1024]),
        "model.n_heads": tune.choice([8, 12, 16]),
        "model.n_layers": tune.choice([6, 12, 18, 24]),
        "model.dropout": tune.uniform(0.05, 0.2),
    }

    return run_hyperparameter_optimization(
        experiment_name="arch_optimization", num_samples=20, scheduler="asha"
    )


def run_efficiency_optimization():
    """Optimize efficiency features (MLA/MoE)."""
    search_space = {
        "efficiency.use_mla": tune.choice([True, False]),
        "efficiency.use_moe": tune.choice([True, False]),
        "efficiency.moe_n_experts": tune.choice([4, 8, 16]),
        "efficiency.moe_top_k": tune.choice([1, 2, 3]),
        "efficiency.moe_load_balancing_weight": tune.uniform(0.001, 0.1),
    }

    return run_hyperparameter_optimization(
        experiment_name="efficiency_optimization", num_samples=25, base_config="efficiency"
    )


# Example usage
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Mnemosyne Ray Tune Hyperparameter Optimization")
    parser.add_argument(
        "--experiment",
        default="quick_test",
        choices=["quick_test", "full_hpo", "lr_opt", "arch_opt", "eff_opt"],
    )
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--ray-address", type=str, help="Ray cluster address")

    args = parser.parse_args()

    if args.experiment == "quick_test":
        run_quick_hpo_test()
    elif args.experiment == "full_hpo":
        run_hyperparameter_optimization(num_samples=args.num_samples, ray_address=args.ray_address)
    elif args.experiment == "lr_opt":
        run_learning_rate_optimization()
    elif args.experiment == "arch_opt":
        run_architecture_optimization()
    elif args.experiment == "eff_opt":
        run_efficiency_optimization()

    print("🎉 Hyperparameter optimization complete!")
