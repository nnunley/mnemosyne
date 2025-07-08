#!/usr/bin/env python3
"""
Fix hyperparameter configurations to avoid sampling issues.
"""

from src.optimization.hyperparams import (
    HyperParam,
    ParamType,
    create_m2_optimized_config,
    create_mercury_inspired_config,
    create_performance_focused_config,
    create_quick_test_config,
)


def analyze_config(config, name):
    """Analyze a config for problematic parameters."""
    print(f"\n🔍 Analyzing {name}:")
    all_params = config.get_all_params()

    issues = []
    for param_name, param in all_params.items():
        if param.param_type == ParamType.CONTINUOUS:
            if param.log_scale and (param.min_val <= 0 or param.max_val <= 0):
                issues.append(
                    f"   ❌ {param_name}: log_scale with min_val={param.min_val}, max_val={param.max_val}"
                )
            elif param.min_val >= param.max_val:
                issues.append(
                    f"   ❌ {param_name}: min_val ({param.min_val}) >= max_val ({param.max_val})"
                )
            elif param.log_scale and param.max_val / param.min_val > 1e10:
                issues.append(
                    f"   ⚠️ {param_name}: very large log range ({param.min_val} to {param.max_val})"
                )

    if issues:
        print("   Issues found:")
        for issue in issues:
            print(issue)
        return issues
    else:
        print("   ✅ No issues found")
        return []


def fix_problematic_params():
    """Fix common problematic parameters."""
    configs = {
        "M2 Optimized": create_m2_optimized_config(),
        "Mercury Inspired": create_mercury_inspired_config(),
        "Quick Test": create_quick_test_config(),
        "Performance Focused": create_performance_focused_config(),
    }

    all_issues = []
    for name, config in configs.items():
        issues = analyze_config(config, name)
        all_issues.extend(issues)

    if all_issues:
        print(f"\n🔧 Fixing common issues...")

        # Fix weight_decay parameter (common culprit)
        for name, config in configs.items():
            all_params = config.get_all_params()
            if "weight_decay" in all_params:
                param = all_params["weight_decay"]
                if param.min_val == 0.0 and param.log_scale:
                    print(f"   Fixing weight_decay in {name}: changing min_val from 0.0 to 1e-6")
                    # Update the parameter
                    config.optimizer_params["weight_decay"] = HyperParam(
                        name="weight_decay",
                        param_type=ParamType.CONTINUOUS,
                        default=param.default,
                        min_val=1e-6,  # Small positive value instead of 0
                        max_val=param.max_val,
                        log_scale=True,
                        description=param.description,
                    )

            # Fix beta_start parameter if problematic
            if "beta_start" in all_params:
                param = all_params["beta_start"]
                if param.min_val == 0.0 and param.log_scale:
                    print(f"   Fixing beta_start in {name}: changing min_val from 0.0 to 1e-6")
                    config.diffusion_params["beta_start"] = HyperParam(
                        name="beta_start",
                        param_type=ParamType.CONTINUOUS,
                        default=param.default,
                        min_val=1e-6,
                        max_val=param.max_val,
                        log_scale=True,
                        description=param.description,
                    )

        print("   ✅ Fixed common issues")

        # Test sampling after fixes
        print(f"\n🧪 Testing sampling after fixes...")
        for name, config in configs.items():
            try:
                sample = config.sample_config()
                print(f"   ✅ {name}: sampling works")
            except Exception as e:
                print(f"   ❌ {name}: sampling failed - {e}")

    else:
        print(f"\n✅ No issues found in any configuration!")


def create_simple_working_config():
    """Create a simple configuration that definitely works."""
    from src.optimization.hyperparams import HyperParamConfig

    config = HyperParamConfig()

    # Simple model parameters
    config.model_params = {
        "d_model": HyperParam(
            name="d_model",
            param_type=ParamType.CATEGORICAL,
            default=512,
            choices=[256, 512, 768],
            description="Model dimension",
        ),
        "num_layers": HyperParam(
            name="num_layers",
            param_type=ParamType.CATEGORICAL,
            default=6,
            choices=[4, 6, 8],
            description="Number of layers",
        ),
        "num_heads": HyperParam(
            name="num_heads",
            param_type=ParamType.CATEGORICAL,
            default=8,
            choices=[4, 8, 12],
            description="Number of attention heads",
        ),
    }

    # Simple training parameters
    config.training_params = {
        "learning_rate": HyperParam(
            name="learning_rate",
            param_type=ParamType.CONTINUOUS,
            default=1e-4,
            min_val=1e-5,
            max_val=1e-3,
            log_scale=True,
            description="Learning rate",
        ),
        "batch_size": HyperParam(
            name="batch_size",
            param_type=ParamType.CATEGORICAL,
            default=4,
            choices=[2, 4, 8],
            description="Batch size",
        ),
        "num_epochs": HyperParam(
            name="num_epochs",
            param_type=ParamType.CATEGORICAL,
            default=10,
            choices=[5, 10, 15, 20],
            description="Number of epochs",
        ),
    }

    # Simple diffusion parameters
    config.diffusion_params = {
        "timesteps": HyperParam(
            name="timesteps",
            param_type=ParamType.CATEGORICAL,
            default=100,
            choices=[50, 100, 200],
            description="Diffusion timesteps",
        ),
        "schedule_type": HyperParam(
            name="schedule_type",
            param_type=ParamType.CATEGORICAL,
            default="cosine",
            choices=["linear", "cosine"],
            description="Noise schedule type",
        ),
    }

    return config


def main():
    """Fix hyperparameter sampling issues."""
    print("🔧 Fixing Hyperparameter Sampling Issues")
    print("=" * 45)

    fix_problematic_params()

    print(f"\n🧪 Testing with simple working config...")
    simple_config = create_simple_working_config()
    try:
        for i in range(5):
            sample = simple_config.sample_config()
            print(
                f"   Sample {i+1}: lr={sample['learning_rate']:.2e}, batch={sample['batch_size']}, d_model={sample['d_model']}"
            )
        print("   ✅ Simple config sampling works perfectly")
    except Exception as e:
        print(f"   ❌ Simple config failed: {e}")

    print(f"\n💡 Recommendations:")
    print("   • Use categorical parameters instead of continuous where possible")
    print("   • For log-scale parameters, ensure min_val > 0 (use 1e-6 instead of 0.0)")
    print("   • Test sampling with: config.sample_config()")
    print("   • Use the simple config for testing optimizers")


if __name__ == "__main__":
    main()
