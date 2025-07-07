#!/usr/bin/env python3
"""
Test the advanced optimizers with a simple objective function.
"""

import numpy as np
from src.optimization.advanced_optimizers import (
    OptunaBayesianOptimizer,
    ParticleSwarmOptimizer,
    DifferentialEvolutionOptimizer
)
from src.optimization.hyperparams import HyperParamConfig, HyperParam, ParamType

def simple_objective(config):
    """Simple quadratic function to test optimizers."""
    x = config.get('x', 0)
    y = config.get('y', 0)
    # Minimize (x-2)^2 + (y-3)^2, so optimal is x=2, y=3
    return -((x - 2)**2 + (y - 3)**2)

def create_simple_config():
    """Create a simple 2D optimization problem."""
    config = HyperParamConfig()
    
    config.model_params = {
        'x': HyperParam(
            name='x',
            param_type=ParamType.CONTINUOUS,
            default=0.0,
            min_val=-5.0,
            max_val=5.0,
            description="X coordinate"
        ),
        'y': HyperParam(
            name='y', 
            param_type=ParamType.CONTINUOUS,
            default=0.0,
            min_val=-5.0,
            max_val=5.0,
            description="Y coordinate"
        )
    }
    
    return config

def test_optimizer(optimizer_class, name, **kwargs):
    """Test a specific optimizer."""
    print(f"\n🧪 Testing {name}")
    print("-" * 30)
    
    config = create_simple_config()
    
    try:
        optimizer = optimizer_class(
            hyperparams=config,
            objective_function=simple_objective,
            **kwargs
        )
        
        result = optimizer.optimize()
        
        best_x = result['best_config']['x']
        best_y = result['best_config']['y']
        best_score = result['best_score']
        
        print(f"✅ {name} succeeded!")
        print(f"   Best point: ({best_x:.3f}, {best_y:.3f})")
        print(f"   Best score: {best_score:.3f}")
        print(f"   Distance from optimal (2,3): {np.sqrt((best_x-2)**2 + (best_y-3)**2):.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ {name} failed: {e}")
        return False

def main():
    """Test all optimizers."""
    print("🚀 Testing Advanced Optimizers")
    print("=" * 40)
    print("Objective: Minimize (x-2)² + (y-3)²")
    print("Optimal point: (2, 3)")
    print("Search space: x,y ∈ [-5, 5]")
    
    results = {}
    
    # Test Bayesian Optimization
    results['bayesian'] = test_optimizer(
        OptunaBayesianOptimizer,
        "Bayesian Optimization (Optuna)",
        n_trials=20,
        maximize=True
    )
    
    # Test Particle Swarm Optimization
    results['pso'] = test_optimizer(
        ParticleSwarmOptimizer,
        "Particle Swarm Optimization",
        n_particles=10,
        n_iterations=10,
        maximize=True
    )
    
    # Test Differential Evolution
    results['de'] = test_optimizer(
        DifferentialEvolutionOptimizer,
        "Differential Evolution",
        population_size=8,
        max_generations=10,
        maximize=True
    )
    
    # Summary
    print(f"\n📊 Summary")
    print("=" * 20)
    for optimizer, success in results.items():
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"   {optimizer}: {status}")
    
    total_passed = sum(results.values())
    print(f"\nTotal: {total_passed}/{len(results)} optimizers working")
    
    if total_passed == len(results):
        print("\n🎉 All optimizers are working correctly!")
        print("You can now use them for hyperparameter optimization.")
    else:
        print("\n⚠️ Some optimizers need fixes before use.")

if __name__ == "__main__":
    main()