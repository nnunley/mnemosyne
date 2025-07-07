#!/usr/bin/env python3
"""
Test minimal optimization with our advanced optimizers.
Uses only the parameters that actually work with our TrainingConfig.
"""

import numpy as np
import json
from pathlib import Path
from src.optimization.hyperparams import HyperParamConfig, HyperParam, ParamType
from src.optimization.advanced_optimizers import (
    OptunaBayesianOptimizer,
    ParticleSwarmOptimizer,
    DifferentialEvolutionOptimizer
)

def create_minimal_config():
    """Create a minimal config that matches our actual TrainingConfig."""
    config = HyperParamConfig()
    
    # Only include parameters that TrainingConfig actually accepts
    config.model_params = {
        'd_model': HyperParam(
            name='d_model',
            param_type=ParamType.CATEGORICAL,
            default=512,
            choices=[256, 512, 768],
            description="Model dimension"
        ),
        'num_layers': HyperParam(
            name='num_layers',
            param_type=ParamType.CATEGORICAL,
            default=6,
            choices=[4, 6, 8],
            description="Number of layers"
        )
    }
    
    config.training_params = {
        'learning_rate': HyperParam(
            name='learning_rate',
            param_type=ParamType.CONTINUOUS,
            default=1e-4,
            min_val=1e-5,
            max_val=1e-3,
            log_scale=True,
            description="Learning rate"
        ),
        'batch_size': HyperParam(
            name='batch_size',
            param_type=ParamType.CATEGORICAL,
            default=4,
            choices=[2, 4, 8],
            description="Batch size"
        ),
        'num_epochs': HyperParam(
            name='num_epochs',
            param_type=ParamType.CATEGORICAL,
            default=10,
            choices=[5, 10, 15],
            description="Number of epochs"
        )
    }
    
    config.diffusion_params = {
        'timesteps': HyperParam(
            name='timesteps',
            param_type=ParamType.CATEGORICAL,
            default=100,
            choices=[50, 100, 200],
            description="Diffusion timesteps"
        )
    }
    
    return config

def simple_objective(config):
    """Simple objective that simulates model training."""
    # Extract key parameters
    lr = config.get('learning_rate', 1e-4)
    batch_size = config.get('batch_size', 4)
    d_model = config.get('d_model', 512)
    num_layers = config.get('num_layers', 6)
    
    # Simulate that certain combinations work better
    # Target: lr around 1e-4, batch_size=4, d_model=512, num_layers=6
    lr_score = -abs(np.log10(lr) + 4)  # Optimal around 1e-4
    batch_score = -abs(batch_size - 4)
    model_score = -abs(d_model - 512) / 100
    layer_score = -abs(num_layers - 6)
    
    total_score = lr_score + batch_score + model_score + layer_score
    
    # Add some noise to make it realistic
    noise = np.random.normal(0, 0.1)
    return total_score + noise

def test_optimizer(optimizer_class, name, config, **kwargs):
    """Test an optimizer with the minimal config."""
    print(f"\n🧪 Testing {name}")
    print("-" * 40)
    
    try:
        optimizer = optimizer_class(
            hyperparams=config,
            objective_function=simple_objective,
            maximize=True,
            **kwargs
        )
        
        result = optimizer.optimize()
        
        print(f"✅ {name} succeeded!")
        print(f"   Best score: {result['best_score']:.3f}")
        print(f"   Best config:")
        for key, value in result['best_config'].items():
            if isinstance(value, float):
                if key == 'learning_rate':
                    print(f"     {key}: {value:.2e}")
                else:
                    print(f"     {key}: {value:.3f}")
            else:
                print(f"     {key}: {value}")
        
        # Test JSON serialization
        json_str = json.dumps(result['best_config'], indent=2, default=str)
        print(f"   JSON serialization: ✅")
        
        return True
        
    except Exception as e:
        print(f"❌ {name} failed: {e}")
        import traceback
        print(f"   Details: {traceback.format_exc()[-200:]}")
        return False

def main():
    """Test minimal optimization."""
    print("🚀 Testing Minimal Optimization Pipeline")
    print("=" * 50)
    
    # Create minimal config
    config = create_minimal_config()
    
    # Test config sampling
    print("🔧 Testing config sampling:")
    try:
        for i in range(3):
            sample = config.sample_config()
            print(f"   Sample {i+1}: {sample}")
        print("   ✅ Config sampling works")
    except Exception as e:
        print(f"   ❌ Config sampling failed: {e}")
        return
    
    # Test optimizers
    optimizers = {
        "Bayesian (Optuna)": (OptunaBayesianOptimizer, {"n_trials": 8}),
        "Particle Swarm": (ParticleSwarmOptimizer, {"n_particles": 6, "n_iterations": 4}),
        "Differential Evolution": (DifferentialEvolutionOptimizer, {"population_size": 5, "max_generations": 3})
    }
    
    results = {}
    for name, (optimizer_class, kwargs) in optimizers.items():
        success = test_optimizer(optimizer_class, name, config, **kwargs)
        results[name] = success
    
    # Summary
    print(f"\n📊 Results Summary")
    print("=" * 25)
    success_count = 0
    for name, success in results.items():
        status = "✅ WORKING" if success else "❌ FAILED"
        print(f"   {name}: {status}")
        if success:
            success_count += 1
    
    print(f"\nTotal: {success_count}/{len(results)} optimizers working")
    
    if success_count == len(results):
        print("\n🎉 All optimizers working with minimal config!")
        print("The issue is likely with the hyperparameter definitions.")
        print("Use this minimal config for quality optimization.")
    else:
        print(f"\n⚠️ Some optimizers still have issues.")

if __name__ == "__main__":
    main()