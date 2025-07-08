"""Quality-focused optimization presets and configurations."""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..advanced_optimizers import (
    DifferentialEvolutionOptimizer,
    OptunaBayesianOptimizer,
    ParticleSwarmOptimizer,
)
from ..hyperparams import HyperParam, HyperParamConfig, ParamType
from ..integration import MercuryOptimizer, OptimizationConfig

logger = logging.getLogger(__name__)

__all__ = ["create_quality_config", "quality_objective_simulated", "run_quality_optimization"]


def create_quality_config() -> HyperParamConfig:
    """Create config focused on quality improvement parameters."""
    config = HyperParamConfig()

    # Model parameters that affect quality
    config.model_params = {
        "d_model": HyperParam(
            name="d_model",
            param_type=ParamType.CATEGORICAL,
            default=512,
            choices=[256, 512, 768],  # Reasonable range for M2
            description="Model dimension - larger often means better quality",
        ),
        "num_layers": HyperParam(
            name="num_layers",
            param_type=ParamType.CATEGORICAL,
            default=6,
            choices=[4, 6, 8, 10],  # More layers for better quality
            description="Number of transformer layers",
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
            default=512,
            choices=[256, 512, 1024, 2048],  # Longer sequences for better context and quality
            description="Maximum sequence length - longer helps with quality",
        ),
    }

    # Training parameters for quality
    config.training_params = {
        "learning_rate": HyperParam(
            name="learning_rate",
            param_type=ParamType.CONTINUOUS,
            default=1e-4,
            min_val=1e-5,
            max_val=5e-4,  # Conservative range for stability
            log_scale=True,
            description="Learning rate - lower often better for quality",
        ),
        "batch_size": HyperParam(
            name="batch_size",
            param_type=ParamType.CATEGORICAL,
            default=4,
            choices=[2, 4, 8],  # Smaller batches often better for quality
            description="Batch size",
        ),
        "num_epochs": HyperParam(
            name="num_epochs",
            param_type=ParamType.CATEGORICAL,
            default=15,
            choices=[10, 15, 20, 25],  # More epochs for better convergence
            description="Number of training epochs",
        ),
        "device": HyperParam(
            name="device",
            param_type=ParamType.CATEGORICAL,
            default="auto",
            choices=["auto"],
            description="Device to use",
        ),
    }

    # Diffusion parameters
    config.diffusion_params = {
        "timesteps": HyperParam(
            name="timesteps",
            param_type=ParamType.CATEGORICAL,
            default=100,
            choices=[50, 100, 200],  # More timesteps for better quality
            description="Diffusion timesteps",
        )
    }

    return config


def quality_objective_simulated(config: Dict[str, Any]) -> float:
    """
    Objective function that simulates training and returns quality score.
    Higher score = better quality (lower expected loss).
    """
    # Extract parameters
    lr = config.get("learning_rate", 1e-4)
    batch_size = config.get("batch_size", 4)
    d_model = config.get("d_model", 512)
    num_layers = config.get("num_layers", 6)
    num_epochs = config.get("num_epochs", 15)
    max_seq_len = config.get("max_seq_len", 256)
    timesteps = config.get("timesteps", 100)

    # Simulate relationship between hyperparameters and model quality
    # Based on the goal of reducing loss from 4.45 to <2.0

    # Learning rate: sweet spot around 1e-4
    lr_score = -abs(np.log10(lr) + 4) * 0.5

    # Batch size: smaller often better for quality
    batch_score = -abs(batch_size - 4) * 0.3

    # Model size: larger generally better (but diminishing returns)
    model_score = (d_model / 1000) + (num_layers / 20)

    # Training: more epochs generally better, longer sequences help quality significantly
    training_score = (num_epochs / 30) + (
        max_seq_len / 1500
    )  # Increased weight for sequence length

    # Diffusion: more timesteps generally better
    diffusion_score = timesteps / 1000

    # Simulate noise and variability
    base_score = lr_score + batch_score + model_score + training_score + diffusion_score

    # Add realistic noise
    noise = np.random.normal(0, 0.1)

    final_score = base_score + noise

    # Convert to simulated loss reduction (higher score = lower loss)
    # Current loss is 4.45, target is <2.0
    simulated_loss = 4.45 - (final_score + 2) * 0.5
    simulated_loss = max(1.0, simulated_loss)  # Don't go below 1.0

    # Return negative loss for maximization (higher score = lower loss)
    return -simulated_loss


def run_quality_optimization(
    strategy: str, trials: int, output_dir: str, use_actual_eval: bool = True
) -> Dict[str, Any]:
    """Run quality optimization with specified strategy.

    Args:
        strategy: Optimization strategy
        trials: Number of trials
        output_dir: Output directory
        use_actual_eval: If True, train actual models; if False, use simulated objective
    """

    config = create_quality_config()

    if use_actual_eval:
        # Use actual model training and evaluation
        opt_config = OptimizationConfig(
            strategy=strategy,
            n_trials=trials,
            maximize=False,  # Minimize loss
            primary_metric="loss",
            secondary_metrics=["f1_score", "accuracy", "precision", "recall"],
            max_training_time=300.0,
            early_stopping_patience=3,
            min_improvement=0.01,
        )

        # Create optimizer with actual training
        mercury_optimizer = MercuryOptimizer(
            base_config=config, optimization_config=opt_config, save_dir=Path(output_dir)
        )

        print(f"🏃 Running {strategy} optimization with {trials} trials (actual training)...")
        print("   This will train real models - may take significant time...")

        start_time = time.time()

        # Setup optimizer based on strategy
        if strategy == "bayesian":
            optimizer = OptunaBayesianOptimizer(
                hyperparams=config,
                objective_function=mercury_optimizer.objective_function,
                n_trials=trials,
                maximize=False,  # Minimize loss
            )
        elif strategy == "pso":
            optimizer = ParticleSwarmOptimizer(
                hyperparams=config,
                objective_function=mercury_optimizer.objective_function,
                n_particles=min(15, trials // 2),
                n_iterations=max(5, trials // 3),
                maximize=False,
            )
        elif strategy == "differential_evolution":
            optimizer = DifferentialEvolutionOptimizer(
                hyperparams=config,
                objective_function=mercury_optimizer.objective_function,
                population_size=min(10, trials // 2),
                max_generations=max(5, trials // 2),
                maximize=False,
            )
        elif strategy in ["grid", "random"]:
            # For grid/random, use simulated for now
            use_actual_eval = False
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        if use_actual_eval and strategy not in ["grid", "random"]:
            result = optimizer.optimize()
            elapsed_time = time.time() - start_time

            # Get best metrics from Mercury optimizer
            best_trial = mercury_optimizer.best_trial
            if best_trial and "all_metrics" in best_trial:
                best_metrics = best_trial["all_metrics"]
                expected_loss = best_metrics.get(
                    "training_loss", best_metrics.get("loss", result["best_score"])
                )
            else:
                expected_loss = result["best_score"]
                best_metrics = {}

            best_score = -expected_loss  # Convert back for consistency
            best_config = result["best_config"]

    if not use_actual_eval or strategy in ["grid", "random"]:
        # Use simulated objective
        print(f"🏃 Running {strategy} optimization with {trials} trials (simulated)...")

        # Setup optimizer based on strategy
        if strategy == "bayesian":
            optimizer = OptunaBayesianOptimizer(
                hyperparams=config,
                objective_function=quality_objective_simulated,
                n_trials=trials,
                maximize=True,
            )
        elif strategy == "pso":
            optimizer = ParticleSwarmOptimizer(
                hyperparams=config,
                objective_function=quality_objective_simulated,
                n_particles=min(15, trials // 2),
                n_iterations=max(5, trials // 3),
                maximize=True,
            )
        elif strategy == "differential_evolution":
            optimizer = DifferentialEvolutionOptimizer(
                hyperparams=config,
                objective_function=quality_objective_simulated,
                population_size=min(10, trials // 2),
                max_generations=max(5, trials // 2),
                maximize=True,
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        result = optimizer.optimize()

        # Convert score back to expected loss
        best_score = result["best_score"]
        expected_loss = -(best_score)  # Convert back from negative
        best_config = result["best_config"]
        best_metrics = {}

    print(f"\n🎉 Optimization Results:")
    print(f"   Best score: {best_score:.3f}")
    print(f"   Expected loss: {expected_loss:.3f}")

    target_loss = 2.0  # Default target
    if expected_loss < target_loss:
        print(f"   🌟 SUCCESS: Expected to achieve target loss <{target_loss}!")
    elif expected_loss < target_loss + 0.5:
        print(f"   ✅ GOOD: Close to target, likely to achieve <{target_loss}")
    elif expected_loss < 3.0:
        print(f"   📈 IMPROVED: Better than current 4.45, may need more trials")
    else:
        print(f"   ⚠️ NEEDS WORK: May need different parameter ranges")

    print(f"\n🏆 Best Configuration:")
    best_config = result["best_config"]
    for key, value in best_config.items():
        if isinstance(value, float):
            if key == "learning_rate":
                print(f"   • {key}: {value:.2e}")
            else:
                print(f"   • {key}: {value:.3f}")
        else:
            print(f"   • {key}: {value}")

    # Save results
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # Prepare results for JSON (convert numpy types)
    json_config = {}
    for k, v in best_config.items():
        if hasattr(v, "item"):  # numpy type
            json_config[k] = v.item()
        else:
            json_config[k] = v

    results = {
        "strategy": strategy,
        "trials": trials,
        "best_score": float(best_score),
        "expected_loss": float(expected_loss),
        "best_config": json_config,
        "target_achieved": bool(expected_loss < target_loss),
    }

    with open(output_dir / "optimization_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n💾 Results saved to: {output_dir}/optimization_results.json")

    return results
