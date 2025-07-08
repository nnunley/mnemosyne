"""
F1-score based quality optimization preset for Mercury diffusion model.
This preset actually trains the model and measures F1 score on validation data.
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from src.optimization.advanced_optimizers import (
    DifferentialEvolutionOptimizer,
    OptunaBayesianOptimizer,
    ParticleSwarmOptimizer,
)
from src.optimization.hyperparams import HyperParam, HyperParamConfig, ParamType
from src.optimization.integration import MercuryOptimizer, OptimizationConfig

logger = logging.getLogger(__name__)


def create_f1_quality_config() -> HyperParamConfig:
    """
    Create hyperparameter configuration optimized for F1 score.
    Focuses on parameters that improve precision and recall.
    """
    config = HyperParamConfig()

    # Override defaults with F1-optimized search spaces
    config.hyperparams = {
        "learning_rate": HyperParam(
            name="learning_rate",
            param_type=ParamType.CONTINUOUS,
            min_val=5e-5,
            max_val=5e-4,
            default=2e-4,
            description="Learning rate - moderate rates for better convergence",
        ),
        "batch_size": HyperParam(
            name="batch_size",
            param_type=ParamType.CATEGORICAL,
            default=4,
            choices=[2, 4, 8],  # Smaller batches for better gradient quality
            description="Batch size - smaller for better F1",
        ),
        "d_model": HyperParam(
            name="d_model",
            param_type=ParamType.CATEGORICAL,
            default=512,
            choices=[256, 384, 512],  # Focus on medium sizes for balance
            description="Model dimension",
        ),
        "num_layers": HyperParam(
            name="num_layers",
            param_type=ParamType.CATEGORICAL,
            default=6,
            choices=[4, 6, 8],  # Moderate depth
            description="Number of transformer layers",
        ),
        "dropout": HyperParam(
            name="dropout",
            param_type=ParamType.CONTINUOUS,
            min_val=0.05,
            max_val=0.2,
            default=0.1,
            description="Dropout rate - prevent overfitting for better F1",
        ),
        "num_heads": HyperParam(
            name="num_heads",
            param_type=ParamType.CATEGORICAL,
            default=8,
            choices=[4, 8],
            description="Number of attention heads",
        ),
        "num_epochs": HyperParam(
            name="num_epochs",
            param_type=ParamType.CATEGORICAL,
            default=3,  # Quick training for optimization
            choices=[2, 3, 5],
            description="Training epochs per trial",
        ),
        "max_seq_len": HyperParam(
            name="max_seq_len",
            param_type=ParamType.CATEGORICAL,
            default=256,
            choices=[128, 256, 512],
            description="Maximum sequence length",
        ),
        "timesteps": HyperParam(
            name="timesteps",
            param_type=ParamType.CATEGORICAL,
            default=100,
            choices=[50, 100, 150],
            description="Diffusion timesteps",
        ),
        "gradient_clip_norm": HyperParam(
            name="gradient_clip_norm",
            param_type=ParamType.CONTINUOUS,
            min_val=0.5,
            max_val=2.0,
            default=1.0,
            description="Gradient clipping max norm",
        ),
    }

    return config


def run_f1_optimization(strategy: str, trials: int, output_dir: str) -> Dict[str, Any]:
    """
    Run F1-based quality optimization with actual model training.

    Args:
        strategy: Optimization strategy ('bayesian', 'pso', 'differential_evolution')
        trials: Number of trials to run
        output_dir: Directory to save results

    Returns:
        Dictionary with optimization results
    """

    # Create F1-optimized config
    base_config = create_f1_quality_config()

    # Create optimization config targeting F1
    opt_config = OptimizationConfig(
        strategy=strategy,
        n_trials=trials,
        maximize=True,  # Maximize F1 score
        primary_metric="f1_score",  # Target F1 score
        secondary_metrics=["accuracy", "precision", "recall", "loss"],
        max_training_time=600.0,  # Allow up to 10 minutes per trial
        early_stopping_patience=3,
        min_improvement=0.01,
    )

    # Create optimizer that will actually train models
    optimizer = MercuryOptimizer(
        base_config=base_config, optimization_config=opt_config, save_dir=Path(output_dir)
    )

    print(f"🎯 Running F1-based optimization")
    print(f"   Strategy: {strategy}")
    print(f"   Trials: {trials}")
    print(f"   Target metric: F1 Score")
    print(f"   This will train actual models - may take some time...")
    print()

    # Run optimization
    start_time = time.time()

    if strategy == "bayesian":
        search_optimizer = OptunaBayesianOptimizer(
            hyperparams=base_config,
            objective_function=optimizer.objective_function,
            n_trials=trials,
            maximize=True,
        )
    elif strategy == "pso":
        search_optimizer = ParticleSwarmOptimizer(
            hyperparams=base_config,
            objective_function=optimizer.objective_function,
            n_particles=min(10, trials // 2),
            n_iterations=max(3, trials // 3),
            maximize=True,
        )
    elif strategy == "differential_evolution":
        search_optimizer = DifferentialEvolutionOptimizer(
            hyperparams=base_config,
            objective_function=optimizer.objective_function,
            population_size=min(8, trials // 2),
            max_generations=max(3, trials // 2),
            maximize=True,
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Run optimization
    result = search_optimizer.optimize()

    elapsed_time = time.time() - start_time

    # Extract results
    best_config = result["best_config"]
    best_f1 = result["best_score"]

    # Get full metrics from best trial
    best_trial = optimizer.best_trial
    if best_trial and "metrics" in best_trial:
        metrics = best_trial["metrics"]
    else:
        metrics = {"f1_score": best_f1}

    print(f"\n🎉 F1 Optimization Results:")
    print(f"   Best F1 Score: {best_f1:.4f}")
    if "precision" in metrics:
        print(f"   Precision: {metrics['precision']:.4f}")
    if "recall" in metrics:
        print(f"   Recall: {metrics['recall']:.4f}")
    if "accuracy" in metrics:
        print(f"   Accuracy: {metrics['accuracy']:.4f}")
    if "training_loss" in metrics:
        print(f"   Training Loss: {metrics['training_loss']:.4f}")
    print(f"   Optimization time: {elapsed_time/60:.1f} minutes")

    # Prepare results for saving
    results = {
        "strategy": strategy,
        "trials": trials,
        "best_f1_score": best_f1,
        "best_config": best_config,
        "metrics": metrics,
        "optimization_time": elapsed_time,
        "target_metric": "f1_score",
        "trial_history": optimizer.trial_history,
    }

    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    import json

    with open(output_path / "f1_optimization_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Also save trial history
    if optimizer.trial_history:
        with open(output_path / "f1_trial_history.json", "w") as f:
            json.dump(optimizer.trial_history, f, indent=2)

    return results
