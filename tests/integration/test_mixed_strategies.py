#!/usr/bin/env python3
"""
Test advanced optimizers with different preset configurations.
Demonstrates compatibility with existing optimization settings.
"""

import json
from pathlib import Path
from src.optimization.hyperparams import (
    create_m2_optimized_config,
    create_mercury_inspired_config,
    create_quick_test_config,
    create_performance_focused_config,
    SearchStrategy
)
from src.optimization.advanced_optimizers import (
    OptunaBayesianOptimizer,
    ParticleSwarmOptimizer,
    DifferentialEvolutionOptimizer
)

def simple_objective(config):
    """Simple objective function for testing."""
    # Simulate a loss function based on learning rate and batch size
    lr = config.get('learning_rate', 1e-4)
    batch_size = config.get('batch_size', 8)
    d_model = config.get('d_model', 512)
    num_layers = config.get('num_layers', 6)
    
    # Simulate that moderate values work better
    lr_penalty = abs(np.log10(lr) + 4)  # Optimal around 1e-4
    batch_penalty = abs(batch_size - 4)  # Optimal around 4
    model_penalty = abs(d_model - 512) / 100  # Optimal around 512
    layer_penalty = abs(num_layers - 6)  # Optimal around 6
    
    # Return negative (for maximization)
    return -(lr_penalty + batch_penalty + model_penalty + layer_penalty)

def test_optimizer_with_preset(optimizer_class, preset_name, preset_config, **optimizer_kwargs):
    """Test an optimizer with a specific preset configuration."""
    print(f"\n🧪 Testing {optimizer_class.__name__} with {preset_name}")
    print("-" * 60)
    
    try:
        optimizer = optimizer_class(
            hyperparams=preset_config,
            objective_function=simple_objective,
            maximize=True,
            **optimizer_kwargs
        )
        
        result = optimizer.optimize()
        best_config = result['best_config']
        best_score = result['best_score']
        
        print(f"✅ Success! Best score: {best_score:.3f}")
        print(f"   Key parameters:")
        if 'learning_rate' in best_config:
            print(f"     • Learning rate: {best_config['learning_rate']:.2e}")
        if 'batch_size' in best_config:
            print(f"     • Batch size: {best_config['batch_size']}")
        if 'd_model' in best_config:
            print(f"     • Model dimension: {best_config['d_model']}")
        if 'num_layers' in best_config:
            print(f"     • Layers: {best_config['num_layers']}")
        
        return True, result
        
    except Exception as e:
        print(f"❌ Failed: {e}")
        return False, None

def main():
    """Test advanced optimizers with different preset configurations."""
    import numpy as np
    global np  # Make np available for objective function
    
    print("🚀 Testing Advanced Optimizers with Existing Presets")
    print("=" * 65)
    
    # Available presets
    presets = {
        "M2 Optimized": create_m2_optimized_config(),
        "Mercury Inspired": create_mercury_inspired_config(),
        "Quick Test": create_quick_test_config(),
        "Performance Focused": create_performance_focused_config()
    }
    
    # Available optimizers
    optimizers = {
        "Bayesian (Optuna)": (OptunaBayesianOptimizer, {"n_trials": 10}),
        "Particle Swarm": (ParticleSwarmOptimizer, {"n_particles": 8, "n_iterations": 5}),
        "Differential Evolution": (DifferentialEvolutionOptimizer, {"population_size": 6, "max_generations": 5})
    }
    
    results = {}
    
    for preset_name, preset_config in presets.items():
        print(f"\n📊 Testing with {preset_name} preset:")
        print(f"   Parameter spaces defined:")
        all_params = preset_config.get_all_params()
        
        # Show a few key parameters
        key_params = ['learning_rate', 'batch_size', 'd_model', 'num_layers', 'timesteps']
        for param_name in key_params:
            if param_name in all_params:
                param = all_params[param_name]
                if param.param_type.value == "categorical":
                    print(f"     • {param_name}: {param.choices}")
                elif param.param_type.value in ["continuous", "discrete"]:
                    range_info = f"[{param.min_val}, {param.max_val}]"
                    if param.log_scale:
                        range_info += " (log)"
                    print(f"     • {param_name}: {range_info}")
        
        preset_results = {}
        
        for opt_name, (opt_class, opt_kwargs) in optimizers.items():
            success, result = test_optimizer_with_preset(
                opt_class, preset_name, preset_config, **opt_kwargs
            )
            preset_results[opt_name] = success
        
        results[preset_name] = preset_results
    
    # Summary
    print(f"\n📈 Compatibility Summary")
    print("=" * 30)
    
    for preset_name, preset_results in results.items():
        success_count = sum(preset_results.values())
        total_count = len(preset_results)
        print(f"\n{preset_name}:")
        for opt_name, success in preset_results.items():
            status = "✅ COMPATIBLE" if success else "❌ INCOMPATIBLE"
            print(f"   {opt_name}: {status}")
        print(f"   Success rate: {success_count}/{total_count}")
    
    # Overall compatibility
    total_tests = sum(len(preset_results) for preset_results in results.values())
    total_successes = sum(sum(preset_results.values()) for preset_results in results.values())
    
    print(f"\n🎯 Overall Compatibility: {total_successes}/{total_tests} ({100*total_successes/total_tests:.1f}%)")
    
    if total_successes == total_tests:
        print("\n🎉 Perfect compatibility! All advanced optimizers work with all existing presets!")
        print("\nYou can use any combination:")
        print("   python optimize.py --preset m2 --strategy bayesian --trials 20")
        print("   python optimize.py --preset mercury --strategy pso --trials 15")
        print("   python optimize.py --preset performance --strategy differential_evolution --trials 25")
    else:
        print("\n⚠️ Some compatibility issues found. Check individual results above.")

if __name__ == "__main__":
    main()