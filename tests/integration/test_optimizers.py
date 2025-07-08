#!/usr/bin/env python3
"""
Test the advanced optimizers with a simple objective function.
"""

import numpy as np
import pytest

from src.optimization.advanced_optimizers import (
    DifferentialEvolutionOptimizer,
    OptunaBayesianOptimizer,
    ParticleSwarmOptimizer,
)
from src.optimization.hyperparams import HyperParam, HyperParamConfig, ParamType


def simple_objective(config):
    """Simple quadratic function to test optimizers."""
    x = config.get("x", 0)
    y = config.get("y", 0)
    # Minimize (x-2)^2 + (y-3)^2, so optimal is x=2, y=3
    return -((x - 2) ** 2 + (y - 3) ** 2)


def create_simple_config():
    """Create a simple 2D optimization problem."""
    config = HyperParamConfig()

    config.model_params = {
        "x": HyperParam(
            name="x",
            param_type=ParamType.CONTINUOUS,
            default=0.0,
            min_val=-5.0,
            max_val=5.0,
            description="X coordinate",
        ),
        "y": HyperParam(
            name="y",
            param_type=ParamType.CONTINUOUS,
            default=0.0,
            min_val=-5.0,
            max_val=5.0,
            description="Y coordinate",
        ),
    }

    return config


def test_optimizer():
    """Test all optimizers with a simple objective."""
    config = create_simple_config()

    # Test Bayesian Optimization
    try:
        optimizer = OptunaBayesianOptimizer(
            hyperparams=config, objective_function=simple_objective, n_trials=20, maximize=True
        )
        result = optimizer.optimize()
        best_x = result["best_config"]["x"]
        best_y = result["best_config"]["y"]
        distance = np.sqrt((best_x - 2) ** 2 + (best_y - 3) ** 2)
        assert distance < 1.0, f"Bayesian optimizer too far from optimal: {distance:.3f}"
    except ImportError as e:
        if "optuna" in str(e):
            pytest.skip("Optuna not installed")

    # Test Particle Swarm Optimization
    optimizer = ParticleSwarmOptimizer(
        hyperparams=config,
        objective_function=simple_objective,
        n_particles=10,
        n_iterations=10,
        maximize=True,
    )
    result = optimizer.optimize()
    best_x = result["best_config"]["x"]
    best_y = result["best_config"]["y"]
    distance = np.sqrt((best_x - 2) ** 2 + (best_y - 3) ** 2)
    assert distance < 1.0, f"PSO too far from optimal: {distance:.3f}"

    # Test Differential Evolution
    optimizer = DifferentialEvolutionOptimizer(
        hyperparams=config,
        objective_function=simple_objective,
        population_size=8,
        max_generations=10,
        maximize=True,
    )
    result = optimizer.optimize()
    best_x = result["best_config"]["x"]
    best_y = result["best_config"]["y"]
    distance = np.sqrt((best_x - 2) ** 2 + (best_y - 3) ** 2)
    assert distance < 1.0, f"DE too far from optimal: {distance:.3f}"


def test_config_creation():
    """Test simple config creation."""
    config = create_simple_config()
    assert "x" in config.model_params
    assert "y" in config.model_params

    sample = config.sample_config()
    assert -5 <= sample["x"] <= 5
    assert -5 <= sample["y"] <= 5
