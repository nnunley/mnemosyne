"""
Unified optimization preset that uses actual model evaluation for all metrics.
Supports multi-objective optimization for quality (loss/F1) and performance.
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.optimization.advanced_optimizers import (
    DifferentialEvolutionOptimizer,
    OptunaBayesianOptimizer,
    ParticleSwarmOptimizer,
)
from src.optimization.hyperparams import HyperParam, HyperParamConfig, ParamType
from src.optimization.integration import MercuryOptimizer, OptimizationConfig

logger = logging.getLogger(__name__)


def create_unified_config(focus: str = "balanced") -> HyperParamConfig:
    """
    Create hyperparameter configuration for unified optimization.

    Args:
        focus: Optimization focus - "quality", "performance", or "balanced"

    Returns:
        HyperParamConfig with appropriate search spaces
    """
    config = HyperParamConfig()

    if focus == "quality":
        # Quality-focused: larger models, smaller batches, more epochs
        config.hyperparams = {
            "learning_rate": HyperParam(
                name="learning_rate",
                param_type=ParamType.CONTINUOUS,
                min_val=5e-5,
                max_val=5e-4,
                default=2e-4,
                description="Learning rate for quality",
            ),
            "batch_size": HyperParam(
                name="batch_size",
                param_type=ParamType.CATEGORICAL,
                default=4,
                choices=[2, 4, 8],
                description="Batch size - smaller for quality",
            ),
            "d_model": HyperParam(
                name="d_model",
                param_type=ParamType.CATEGORICAL,
                default=512,
                choices=[384, 512, 768],  # Larger models
                description="Model dimension",
            ),
            "num_layers": HyperParam(
                name="num_layers",
                param_type=ParamType.CATEGORICAL,
                default=6,
                choices=[6, 8, 10],  # Deeper models
                description="Number of transformer layers",
            ),
            "num_epochs": HyperParam(
                name="num_epochs",
                param_type=ParamType.CATEGORICAL,
                default=5,
                choices=[3, 5, 8],
                description="Training epochs",
            ),
        }
    elif focus == "performance":
        # Performance-focused: smaller models, larger batches, fewer epochs
        config.hyperparams = {
            "learning_rate": HyperParam(
                name="learning_rate",
                param_type=ParamType.CONTINUOUS,
                min_val=1e-4,
                max_val=1e-3,
                default=5e-4,
                description="Learning rate for speed",
            ),
            "batch_size": HyperParam(
                name="batch_size",
                param_type=ParamType.CATEGORICAL,
                default=16,
                choices=[8, 16, 32],
                description="Batch size - larger for throughput",
            ),
            "d_model": HyperParam(
                name="d_model",
                param_type=ParamType.CATEGORICAL,
                default=256,
                choices=[128, 256, 384],  # Smaller models
                description="Model dimension",
            ),
            "num_layers": HyperParam(
                name="num_layers",
                param_type=ParamType.CATEGORICAL,
                default=4,
                choices=[2, 4, 6],  # Shallower models
                description="Number of transformer layers",
            ),
            "num_epochs": HyperParam(
                name="num_epochs",
                param_type=ParamType.CATEGORICAL,
                default=2,
                choices=[1, 2, 3],
                description="Training epochs",
            ),
        }
    else:  # balanced
        config.hyperparams = {
            "learning_rate": HyperParam(
                name="learning_rate",
                param_type=ParamType.CONTINUOUS,
                min_val=5e-5,
                max_val=8e-4,
                default=2e-4,
                description="Learning rate",
            ),
            "batch_size": HyperParam(
                name="batch_size",
                param_type=ParamType.CATEGORICAL,
                default=8,
                choices=[4, 8, 16],
                description="Batch size",
            ),
            "d_model": HyperParam(
                name="d_model",
                param_type=ParamType.CATEGORICAL,
                default=384,
                choices=[256, 384, 512],
                description="Model dimension",
            ),
            "num_layers": HyperParam(
                name="num_layers",
                param_type=ParamType.CATEGORICAL,
                default=6,
                choices=[4, 6, 8],
                description="Number of transformer layers",
            ),
            "num_epochs": HyperParam(
                name="num_epochs",
                param_type=ParamType.CATEGORICAL,
                default=3,
                choices=[2, 3, 5],
                description="Training epochs",
            ),
        }

    # Common parameters for all focuses
    common_params = {
        "dropout": HyperParam(
            name="dropout",
            param_type=ParamType.CONTINUOUS,
            min_val=0.05,
            max_val=0.25,
            default=0.1,
            description="Dropout rate",
        ),
        "num_heads": HyperParam(
            name="num_heads",
            param_type=ParamType.CATEGORICAL,
            default=8,
            choices=[4, 8, 12],
            description="Number of attention heads",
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

    config.hyperparams.update(common_params)
    return config


def run_unified_optimization(
    strategy: str,
    trials: int,
    output_dir: str,
    objectives: List[str] = None,
    weights: Optional[Dict[str, float]] = None,
    focus: str = "balanced",
) -> Dict[str, Any]:
    """
    Run unified optimization with actual model training and evaluation.

    Args:
        strategy: Optimization strategy ('bayesian', 'pso', 'differential_evolution')
        trials: Number of trials to run
        output_dir: Directory to save results
        objectives: List of objectives to optimize (default: ['loss', 'f1_score', 'throughput'])
        weights: Weights for each objective in multi-objective optimization
        focus: Optimization focus - "quality", "performance", or "balanced"

    Returns:
        Dictionary with optimization results
    """

    if objectives is None:
        objectives = ["loss", "f1_score", "throughput"]

    if weights is None:
        # Default weights based on focus
        if focus == "quality":
            weights = {"loss": 0.4, "f1_score": 0.5, "throughput": 0.1}
        elif focus == "performance":
            weights = {"loss": 0.1, "f1_score": 0.2, "throughput": 0.7}
        else:  # balanced
            weights = {"loss": 0.3, "f1_score": 0.4, "throughput": 0.3}

    # Normalize weights
    total_weight = sum(weights.values())
    weights = {k: v / total_weight for k, v in weights.items()}

    # Create configuration
    base_config = create_unified_config(focus)

    # Create optimization config
    # For multi-objective, we'll use a weighted combination
    primary_metric = "combined_score"  # Custom metric
    secondary_metrics = objectives + ["accuracy", "precision", "recall", "params_millions"]

    opt_config = OptimizationConfig(
        strategy=strategy,
        n_trials=trials,
        maximize=True,  # Maximize combined score
        primary_metric=primary_metric,
        secondary_metrics=secondary_metrics,
        max_training_time=300.0,  # 5 minutes per trial
        early_stopping_patience=3,
        min_improvement=0.01,
    )

    # Create custom objective function wrapper
    class MultiObjectiveWrapper:
        def __init__(self, optimizer, weights, objectives):
            self.optimizer = optimizer
            self.weights = weights
            self.objectives = objectives

        def __call__(self, hyperparams):
            # Get raw metrics from actual training
            score, metrics = self.optimizer.objective_function(hyperparams)

            # Calculate combined score
            combined_score = 0.0

            for obj in self.objectives:
                if obj in metrics:
                    value = metrics[obj]

                    # Normalize metrics to 0-1 range
                    if obj == "loss":
                        # Lower is better, assume loss in range [1, 10]
                        normalized = 1.0 - min(value, 10.0) / 10.0
                    elif obj == "f1_score":
                        # Already in [0, 1]
                        normalized = value
                    elif obj == "throughput":
                        # Assume throughput in range [0, 1000]
                        normalized = min(value, 1000.0) / 1000.0
                    else:
                        normalized = value

                    combined_score += self.weights.get(obj, 0.0) * normalized

            # Store combined score in metrics
            metrics["combined_score"] = combined_score

            return combined_score, metrics

    # Create base optimizer
    base_optimizer = MercuryOptimizer(
        base_config=base_config, optimization_config=opt_config, save_dir=Path(output_dir)
    )

    # Wrap with multi-objective logic
    multi_obj_function = MultiObjectiveWrapper(base_optimizer, weights, objectives)

    print(f"🎯 Running Unified Optimization")
    print(f"   Focus: {focus}")
    print(f"   Strategy: {strategy}")
    print(f"   Trials: {trials}")
    print(f"   Objectives: {', '.join(objectives)}")
    print(f"   Weights: {weights}")
    print(f"   This will train actual models - may take time...")
    print()

    # Run optimization
    start_time = time.time()

    if strategy == "bayesian":
        search_optimizer = OptunaBayesianOptimizer(
            hyperparams=base_config,
            objective_function=multi_obj_function,
            n_trials=trials,
            maximize=True,
        )
    elif strategy == "pso":
        search_optimizer = ParticleSwarmOptimizer(
            hyperparams=base_config,
            objective_function=multi_obj_function,
            n_particles=min(10, trials // 2),
            n_iterations=max(3, trials // 3),
            maximize=True,
        )
    elif strategy == "differential_evolution":
        search_optimizer = DifferentialEvolutionOptimizer(
            hyperparams=base_config,
            objective_function=multi_obj_function,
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
    best_score = result["best_score"]

    # Get full metrics from best trial
    best_trial = base_optimizer.best_trial
    if best_trial and "all_metrics" in best_trial:
        metrics = best_trial["all_metrics"]
    else:
        metrics = {"combined_score": best_score}

    print(f"\n🎉 Unified Optimization Results:")
    print(f"   Combined Score: {best_score:.4f}")
    for obj in objectives:
        if obj in metrics:
            if obj == "loss":
                print(f"   Loss: {metrics[obj]:.4f}")
            elif obj == "f1_score":
                print(f"   F1 Score: {metrics[obj]:.4f}")
            elif obj == "throughput":
                print(f"   Throughput: {metrics[obj]:.1f} tokens/sec")
    print(f"   Optimization time: {elapsed_time/60:.1f} minutes")

    # Prepare results
    results = {
        "strategy": strategy,
        "trials": trials,
        "focus": focus,
        "objectives": objectives,
        "weights": weights,
        "best_combined_score": best_score,
        "best_config": best_config,
        "metrics": metrics,
        "optimization_time": elapsed_time,
        "trial_history": base_optimizer.trial_history,
    }

    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    import json

    with open(output_path / "unified_optimization_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Save trial history
    if base_optimizer.trial_history:
        with open(output_path / "unified_trial_history.json", "w") as f:
            json.dump(base_optimizer.trial_history, f, indent=2)

    return results
