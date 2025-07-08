#!/usr/bin/env python3
"""
Test advanced optimizers with different preset configurations.
Demonstrates compatibility with existing optimization settings.
"""

import numpy as np
import pytest

from src.optimization.advanced_optimizers import (
    DifferentialEvolutionOptimizer,
    OptunaBayesianOptimizer,
    ParticleSwarmOptimizer,
)
from src.optimization.hyperparams import (
    create_m2_optimized_config,
    create_mercury_inspired_config,
    create_performance_focused_config,
    create_quick_test_config,
)


def simple_objective(config):
    """Simple objective function for testing."""
    # Simulate a loss function based on learning rate and batch size
    lr = config.get("learning_rate", 1e-4)
    batch_size = config.get("batch_size", 8)
    d_model = config.get("d_model", 512)
    num_layers = config.get("num_layers", 6)

    # Simulate that moderate values work better
    lr_penalty = abs(np.log10(lr) + 4)  # Optimal around 1e-4
    batch_penalty = abs(batch_size - 4)  # Optimal around 4
    model_penalty = abs(d_model - 512) / 100  # Optimal around 512
    layer_penalty = abs(num_layers - 6)  # Optimal around 6

    # Return negative (for maximization)
    return -(lr_penalty + batch_penalty + model_penalty + layer_penalty)


def test_optimizer_with_preset():
    """Test all optimizers with all preset configurations."""
    # Available presets
    presets = {
        "M2 Optimized": create_m2_optimized_config(),
        "Mercury Inspired": create_mercury_inspired_config(),
        "Quick Test": create_quick_test_config(),
        "Performance Focused": create_performance_focused_config(),
    }

    # Available optimizers
    optimizers = {
        "Particle Swarm": (ParticleSwarmOptimizer, {"n_particles": 8, "n_iterations": 5}),
        "Differential Evolution": (
            DifferentialEvolutionOptimizer,
            {"population_size": 6, "max_generations": 5},
        ),
    }

    # Only add Optuna optimizer if available
    try:
        import optuna

        optimizers["Bayesian (Optuna)"] = (OptunaBayesianOptimizer, {"n_trials": 10})
    except ImportError:
        pass

    failed_combinations = []

    for preset_name, preset_config in presets.items():
        for opt_name, (opt_class, opt_kwargs) in optimizers.items():
            try:
                optimizer = opt_class(
                    hyperparams=preset_config,
                    objective_function=simple_objective,
                    maximize=True,
                    **opt_kwargs,
                )
                result = optimizer.optimize()
                assert "best_config" in result
                assert "best_score" in result
            except Exception as e:
                failed_combinations.append((preset_name, opt_name, str(e)))

    if failed_combinations:
        failure_msg = "\n".join(
            f"  - {preset} + {opt}: {err}" for preset, opt, err in failed_combinations
        )
        pytest.fail(f"Failed combinations:\n{failure_msg}")


def test_preset_config_creation():
    """Test that all preset configs can be created."""
    presets = [
        create_m2_optimized_config(),
        create_mercury_inspired_config(),
        create_quick_test_config(),
        create_performance_focused_config(),
    ]

    for preset in presets:
        # Test that we can sample from each preset
        sample = preset.sample_config()
        assert isinstance(sample, dict)
        assert len(sample) > 0
