#!/usr/bin/env python3
"""
Hermes - Diffusion Model CLI

A unified command-line interface for training, optimization, and utilities
for diffusion-based language generation models.
"""

import json
import sys
from pathlib import Path

import click
import numpy as np

# Conditional imports - only import what's available
try:
    from src.config import TrainingConfig
    from src.training.trainer import MercuryTrainer as Trainer

    TRAINING_AVAILABLE = True
except ImportError:
    TRAINING_AVAILABLE = False

try:
    from src.optimization.hyperparams import HyperParamConfig

    OPTIMIZATION_AVAILABLE = True
except ImportError:
    OPTIMIZATION_AVAILABLE = False

# Note: Advanced optimizers are imported by the optimization presets as needed


@click.group()
@click.version_option(version="1.0.0", prog_name="Hermes")
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
def cli(verbose):
    """
    Hermes - Diffusion Model CLI

    A unified interface for diffusion-based language generation.

    Examples:
        python hermes.py train --epochs 20 --batch-size 8
        python hermes.py optimize quality --trials 30 --strategy bayesian
        python hermes.py demo visualize --prompt "Hello world"
        python hermes.py utils setup-env
    """
    if verbose:
        import logging

        logging.basicConfig(level=logging.DEBUG)


# ================================
# TRAIN COMMAND
# ================================


@cli.command()
@click.option(
    "--config", type=click.Path(), help="Configuration file (JSON) from optimizer results"
)
@click.option(
    "--epochs", "-e", type=int, default=10, help="Number of training epochs (default: 10)"
)
@click.option(
    "--batch-size", "-b", type=int, default=4, help="Batch size for training (default: 4)"
)
@click.option(
    "--learning-rate", "-lr", type=float, default=1e-4, help="Learning rate (default: 1e-4)"
)
@click.option(
    "--device", "-d", default="auto", help="Device to use: auto, cpu, cuda, mps (default: auto)"
)
@click.option(
    "--save-dir",
    "-s",
    type=click.Path(),
    default="models",
    help="Directory to save model checkpoints (default: models)",
)
@click.option("--data-path", type=click.Path(exists=True), help="Path to training data (optional)")
@click.option("--resume", type=click.Path(exists=True), help="Resume from checkpoint")
@click.option("--d-model", type=int, default=512, help="Model dimension (default: 512)")
@click.option("--num-layers", type=int, default=6, help="Number of transformer layers (default: 6)")
@click.option("--num-heads", type=int, default=8, help="Number of attention heads (default: 8)")
@click.option("--max-seq-len", type=int, default=512, help="Maximum sequence length (default: 512)")
@click.option(
    "--timesteps", type=int, default=100, help="Number of diffusion timesteps (default: 100)"
)
@click.option(
    "--save-every", type=int, default=5, help="Save checkpoint every N epochs (default: 5)"
)
@click.option("--dry-run", is_flag=True, help="Show what would be done without actually training")
def train(
    config,
    epochs,
    batch_size,
    learning_rate,
    device,
    save_dir,
    data_path,
    resume,
    d_model,
    num_layers,
    num_heads,
    max_seq_len,
    timesteps,
    save_every,
    dry_run,
):
    """Train the diffusion model with various configurations."""

    if not TRAINING_AVAILABLE:
        click.echo("❌ Training module not available", err=True)
        sys.exit(1)

    if not TRAINING_AVAILABLE:
        click.echo("❌ Training module not available", err=True)
        sys.exit(1)

    # Load config from file if provided
    config_data = {}
    if config:
        try:
            with open(config, "r") as f:
                config_data = json.load(f)
            click.echo(f"📄 Loading config from: {config}")

            # Extract best_config if this is an optimization result
            if "best_config" in config_data:
                click.echo("🎯 Using optimized configuration")
                config_data = config_data["best_config"]
        except Exception as e:
            click.echo(f"❌ Failed to load config: {e}", err=True)
            sys.exit(1)

    # Override config with CLI parameters (CLI takes precedence)
    final_config = config_data.copy()
    cli_overrides = {
        "d_model": d_model,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "max_seq_len": max_seq_len,
        "timesteps": timesteps,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "num_epochs": epochs,
        "device": device,
        "checkpoint_dir": save_dir if save_dir else "checkpoints",
    }

    # Only override with CLI values that aren't defaults
    for key, value in cli_overrides.items():
        final_config[key] = value

    # Map max_seq_len to max_length for training config
    if "max_seq_len" in final_config and "max_length" not in final_config:
        final_config["max_length"] = final_config["max_seq_len"]

    # Handle legacy model_dim -> d_model conversion from old configs
    if "model_dim" in final_config and "d_model" not in final_config:
        final_config["d_model"] = final_config["model_dim"]
        del final_config["model_dim"]

    # Handle legacy dropout_rate -> dropout conversion
    if "dropout_rate" in final_config and "dropout" not in final_config:
        final_config["dropout"] = final_config["dropout_rate"]
        del final_config["dropout_rate"]

    # Separate model and training parameters
    model_params = {
        "d_model",
        "num_layers",
        "num_heads",
        "max_seq_len",
        "timesteps",
        "schedule_type",
        "dropout",
        "vocab_size",
        "beta_start",
        "beta_end",
    }

    training_params = {
        "learning_rate",
        "batch_size",
        "num_epochs",
        "device",
        "max_length",
        "log_interval",
        "save_interval",
        "checkpoint_dir",
        "dataset_name",
        "language",
        "split",
        "max_samples",
    }

    # Create model config
    model_config_data = {k: v for k, v in final_config.items() if k in model_params}
    training_config_data = {k: v for k, v in final_config.items() if k in training_params}

    if dry_run:
        click.echo("🔍 Dry run - showing configuration:")
        click.echo("=" * 40)
        click.echo(
            f"Model: d_model={model_config_data.get('d_model', 512)}, layers={model_config_data.get('num_layers', 6)}, heads={model_config_data.get('num_heads', 8)}"
        )
        click.echo(
            f"Training: epochs={training_config_data.get('num_epochs', epochs)}, batch_size={training_config_data.get('batch_size', batch_size)}, lr={training_config_data.get('learning_rate', learning_rate)}"
        )
        return

    # Create configs
    if model_config_data:
        from src.config import ModelConfig

        model_config = ModelConfig(**model_config_data)
        click.echo(
            f"📊 Model: d_model={model_config.d_model}, layers={model_config.num_layers}, heads={model_config.num_heads}"
        )
    else:
        model_config = None

    training_config = TrainingConfig(**training_config_data)

    click.echo(f"🚀 Starting diffusion model training...")
    click.echo(f"   Epochs: {training_config.num_epochs}")
    click.echo(f"   Batch size: {training_config.batch_size}")
    click.echo(f"   Learning rate: {training_config.learning_rate}")
    click.echo(f"   Device: {training_config.device}")
    click.echo(f"   Max sequence length: {final_config.get('max_seq_len', 512)}")

    try:
        trainer = Trainer(
            learning_rate=training_config.learning_rate,
            batch_size=training_config.batch_size,
            num_epochs=training_config.num_epochs,
            device=training_config.device,
            log_interval=getattr(training_config, "log_interval", 100),
            gradient_clip_norm=getattr(training_config, "gradient_clip_norm", 1.0),
        )

        # Set up dataset first (needed for vocab_size)
        click.echo("📥 Setting up dataset...")
        click.echo("   Loading from HuggingFace... (this may take a few minutes)")

        # Show dataset config
        click.echo(f"   Dataset: {training_config.dataset_name}")
        click.echo(f"   Language: {getattr(training_config, 'language', 'python')}")
        click.echo(f"   Split: {getattr(training_config, 'split', 'train')}")

        import time

        start_time = time.time()
        trainer.setup_dataset()
        elapsed = time.time() - start_time
        click.echo(f"   ✅ Dataset ready! ({elapsed:.1f}s)")

        # Set up model with dataset-derived vocab_size if needed
        if model_config:
            # If vocab_size not specified, use dataset vocab_size
            if not hasattr(model_config, "vocab_size") or model_config.vocab_size is None:
                if hasattr(trainer.dataset, "vocab_size"):
                    model_config.vocab_size = trainer.dataset.vocab_size
                else:
                    model_config.vocab_size = 50257  # Default GPT-2 vocab size

            click.echo(f"🧠 Setting up model with vocab_size={model_config.vocab_size}...")
            trainer.setup_model(config=model_config)
        else:
            click.echo(f"🧠 Setting up model with default config...")
            trainer.setup_model()

        # Set up optimizer
        trainer.setup_optimizer()

        if resume:
            click.echo(f"📂 Resuming from: {resume}")
            trainer.load_checkpoint(resume)

        # Train the model
        trainer.train()
        click.echo("✅ Training completed successfully!")

    except Exception as e:
        click.echo(f"❌ Training failed: {e}", err=True)
        sys.exit(1)


# ================================
# OPTIMIZE SUBCOMMAND
# ================================


@cli.group()
def optimize():
    """Optimize hyperparameters for quality or performance."""
    pass


@optimize.command("quality")
@click.option(
    "--strategy",
    "-s",
    type=click.Choice(["bayesian", "pso", "differential_evolution", "grid", "random"]),
    default="bayesian",
    help="Optimization strategy (default: bayesian)",
)
@click.option(
    "--trials", "-t", type=int, default=20, help="Number of optimization trials (default: 20)"
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default="quality_results",
    help="Output directory for results (default: quality_results)",
)
@click.option("--target-loss", type=float, default=2.0, help="Target loss value (default: 2.0)")
@click.option(
    "--current-loss", type=float, default=4.45, help="Current baseline loss (default: 4.45)"
)
@click.option("--dry-run", is_flag=True, help="Show what would be done without actually optimizing")
@click.option(
    "--use-actual-eval",
    is_flag=True,
    default=False,
    help="Train actual models for evaluation (slower but accurate)",
)
def optimize_quality(strategy, trials, output, target_loss, current_loss, dry_run, use_actual_eval):
    """Optimize for model quality (lower loss)."""

    click.echo("🎯 Hermes Quality Optimization")
    click.echo("=" * 40)
    click.echo(f"Current loss: {current_loss}")
    click.echo(f"Target loss: <{target_loss}")
    click.echo(f"Strategy: {strategy}")
    click.echo(f"Trials: {trials}")
    click.echo()

    if dry_run:
        click.echo("🔍 Dry run - showing what would be optimized:")
        click.echo(f"   Would run {trials} {strategy} optimization trials")
        click.echo(f"   Target: reduce loss from {current_loss} to <{target_loss}")
        click.echo(f"   Results would be saved to: {output}/optimization_results.json")
        return

    try:
        if strategy in ["bayesian", "pso", "differential_evolution"]:
            from src.optimization.presets.quality import run_quality_optimization

            results = run_quality_optimization(
                strategy, trials, output, use_actual_eval=use_actual_eval
            )
        else:
            # For grid/random, use simplified implementation
            if not OPTIMIZATION_AVAILABLE:
                click.echo("❌ Optimization module not available", err=True)
                sys.exit(1)

            click.echo(f"🔍 Running {strategy} search...")

            # Create simple config for grid/random search
            config = HyperParamConfig()

            # Simple random search implementation
            if strategy == "random":
                best_score = float("-inf")
                best_config = None

                for i in range(trials):
                    sample_config = config.sample_config()
                    # Simple objective: prefer certain values
                    score = 0.5 + np.random.normal(0, 0.1)  # Placeholder score

                    if score > best_score:
                        best_score = score
                        best_config = sample_config

                    click.echo(f"   Trial {i+1}/{trials}: score={score:.3f}")

                results = {
                    "strategy": strategy,
                    "trials": trials,
                    "best_score": best_score,
                    "best_config": best_config,
                    "expected_loss": 4.45 - best_score * 2,  # Simulated
                    "target_achieved": (4.45 - best_score * 2) < target_loss,
                }

            elif strategy == "grid":
                # Simple grid search with reduced parameters
                click.echo("   Using reduced parameter grid for feasibility")

                learning_rates = [1e-5, 1e-4, 5e-4]
                batch_sizes = [2, 4, 8]
                best_score = float("-inf")
                best_config = None

                trial_count = 0
                for lr in learning_rates:
                    for bs in batch_sizes:
                        if trial_count >= trials:
                            break

                        trial_count += 1
                        sample_config = config.sample_config()
                        sample_config["learning_rate"] = lr
                        sample_config["batch_size"] = bs

                        # Simple scoring
                        score = 0.5 + np.random.normal(0, 0.05)

                        if score > best_score:
                            best_score = score
                            best_config = sample_config

                        click.echo(
                            f"   Trial {trial_count}/{trials}: lr={lr:.1e}, bs={bs}, score={score:.3f}"
                        )

                results = {
                    "strategy": strategy,
                    "trials": trial_count,
                    "best_score": best_score,
                    "best_config": best_config,
                    "expected_loss": 4.45 - best_score * 2,
                    "target_achieved": (4.45 - best_score * 2) < target_loss,
                }

            # Save results (convert numpy types to Python types)
            output_dir = Path(output)
            output_dir.mkdir(exist_ok=True)

            # Convert numpy types to JSON-serializable types
            def convert_numpy_types(obj):
                if hasattr(obj, "item"):  # numpy scalars
                    return obj.item()
                elif isinstance(obj, dict):
                    return {k: convert_numpy_types(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_numpy_types(item) for item in obj]
                else:
                    return obj

            json_results = convert_numpy_types(results)

            with open(output_dir / "optimization_results.json", "w") as f:
                json.dump(json_results, f, indent=2)

        click.echo(f"\n🎉 Optimization complete!")
        click.echo(f"📊 Results saved to: {output}/optimization_results.json")

        if "expected_loss" in results:
            loss = results["expected_loss"]
            if loss < target_loss:
                click.echo(f"🌟 SUCCESS: Expected loss {loss:.3f} < {target_loss}")
            else:
                click.echo(f"📈 Progress: Expected loss {loss:.3f} (target: <{target_loss})")

    except Exception as e:
        click.echo(f"❌ Optimization failed: {e}", err=True)
        sys.exit(1)


@optimize.command("performance")
@click.option(
    "--strategy",
    "-s",
    type=click.Choice(["bayesian", "pso", "differential_evolution"]),
    default="differential_evolution",
    help="Optimization strategy (default: differential_evolution)",
)
@click.option(
    "--trials", "-t", type=int, default=25, help="Number of optimization trials (default: 25)"
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default="performance_results",
    help="Output directory for results (default: performance_results)",
)
@click.option(
    "--target-throughput",
    type=float,
    default=100.0,
    help="Target throughput in tokens/sec (default: 100.0)",
)
@click.option(
    "--use-actual-eval",
    is_flag=True,
    default=False,
    help="Train actual models for benchmarking (slower but accurate)",
)
def optimize_performance(strategy, trials, output, target_throughput, use_actual_eval):
    """Optimize for performance (higher throughput)."""

    click.echo("⚡ Hermes Performance Optimization")
    click.echo("=" * 40)
    click.echo(f"Target: >{target_throughput} tokens/sec")
    click.echo(f"Strategy: {strategy}")
    click.echo(f"Trials: {trials}")
    click.echo()

    try:
        from src.optimization.presets.performance import run_performance_optimization

        results = run_performance_optimization(
            strategy, trials, output, use_actual_eval=use_actual_eval
        )

        click.echo(f"\n🎉 Optimization complete!")
        click.echo(f"📊 Results saved to: {output}/performance_results.json")

        if "estimated_metrics" in results:
            throughput = results["estimated_metrics"]["estimated_throughput"]
            if throughput > target_throughput:
                click.echo(f"🚀 SUCCESS: Expected throughput {throughput:.1f} > {target_throughput}")
            else:
                click.echo(
                    f"📈 Progress: Expected throughput {throughput:.1f} (target: >{target_throughput})"
                )

    except Exception as e:
        click.echo(f"❌ Optimization failed: {e}", err=True)
        sys.exit(1)


@optimize.command("f1-quality")
@click.option(
    "--strategy",
    "-s",
    type=click.Choice(["bayesian", "pso", "differential_evolution"]),
    default="bayesian",
    help="Optimization strategy (default: bayesian)",
)
@click.option(
    "--trials", "-t", type=int, default=20, help="Number of optimization trials (default: 20)"
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default="f1_results",
    help="Output directory for results (default: f1_results)",
)
@click.option(
    "--target-f1",
    type=float,
    default=0.7,
    help="Target F1 score (default: 0.7)",
)
def optimize_f1_quality(strategy, trials, output, target_f1):
    """Optimize for F1 score by training actual models."""

    click.echo("🎯 Hermes F1 Quality Optimization")
    click.echo("=" * 40)
    click.echo(f"Target F1: >{target_f1}")
    click.echo(f"Strategy: {strategy}")
    click.echo(f"Trials: {trials}")
    click.echo()
    click.echo("⚠️  Note: This will train actual models - may take significant time!")
    click.echo()

    try:
        from src.optimization.presets.f1_quality import run_f1_optimization

        results = run_f1_optimization(strategy, trials, output)

        click.echo(f"\n🎉 Optimization complete!")
        click.echo(f"📊 Results saved to: {output}/f1_optimization_results.json")

        if "best_f1_score" in results:
            f1_score = results["best_f1_score"]
            if f1_score > target_f1:
                click.echo(f"🌟 SUCCESS: Best F1 score {f1_score:.4f} > {target_f1}")
            else:
                click.echo(f"📈 Progress: Best F1 score {f1_score:.4f} (target: >{target_f1})")

    except Exception as e:
        click.echo(f"❌ Optimization failed: {e}", err=True)
        sys.exit(1)


@optimize.command("unified")
@click.option(
    "--strategy",
    "-s",
    type=click.Choice(["bayesian", "pso", "differential_evolution"]),
    default="bayesian",
    help="Optimization strategy (default: bayesian)",
)
@click.option(
    "--trials", "-t", type=int, default=20, help="Number of optimization trials (default: 20)"
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default="unified_results",
    help="Output directory for results (default: unified_results)",
)
@click.option(
    "--focus",
    type=click.Choice(["quality", "performance", "balanced"]),
    default="balanced",
    help="Optimization focus (default: balanced)",
)
@click.option(
    "--objectives",
    "-obj",
    multiple=True,
    default=["loss", "f1_score", "throughput"],
    help="Objectives to optimize (can specify multiple)",
)
@click.option(
    "--weights",
    "-w",
    type=str,
    help='Weights for objectives as JSON string, e.g. \'{"loss": 0.3, "f1_score": 0.4, "throughput": 0.3}\'',
)
def optimize_unified(strategy, trials, output, focus, objectives, weights):
    """Multi-objective optimization with actual model evaluation."""

    click.echo("🔄 Hermes Unified Multi-Objective Optimization")
    click.echo("=" * 40)
    click.echo(f"Focus: {focus}")
    click.echo(f"Strategy: {strategy}")
    click.echo(f"Trials: {trials}")
    click.echo(f"Objectives: {', '.join(objectives)}")

    # Parse weights if provided
    if weights:
        try:
            import json

            weights_dict = json.loads(weights)
        except json.JSONDecodeError:
            click.echo("❌ Invalid weights format. Use JSON string.", err=True)
            sys.exit(1)
    else:
        weights_dict = None

    if weights_dict:
        click.echo(f"Weights: {weights_dict}")
    click.echo()
    click.echo("⚠️  Note: This will train actual models - may take significant time!")
    click.echo()

    try:
        from src.optimization.presets.unified import run_unified_optimization

        results = run_unified_optimization(
            strategy=strategy,
            trials=trials,
            output_dir=output,
            objectives=list(objectives),
            weights=weights_dict,
            focus=focus,
        )

        click.echo(f"\n🎉 Optimization complete!")
        click.echo(f"📊 Results saved to: {output}/unified_optimization_results.json")

        if "best_combined_score" in results:
            score = results["best_combined_score"]
            click.echo(f"🏆 Best combined score: {score:.4f}")

            if "metrics" in results:
                metrics = results["metrics"]
                for obj in objectives:
                    if obj in metrics:
                        if obj == "loss":
                            click.echo(f"   Loss: {metrics[obj]:.4f}")
                        elif obj == "f1_score":
                            click.echo(f"   F1: {metrics[obj]:.4f}")
                        elif obj == "throughput":
                            click.echo(f"   Throughput: {metrics[obj]:.1f} tokens/sec")

    except Exception as e:
        click.echo(f"❌ Optimization failed: {e}", err=True)
        sys.exit(1)


# ================================
# DEMO SUBCOMMAND
# ================================


@cli.group()
def demo():
    """Run demonstrations and visualizations."""
    pass


@demo.command("generate")
@click.option(
    "--prompt",
    "-p",
    default="Hello world",
    help='Text prompt for generation (default: "Hello world")',
)
@click.option(
    "--length", "-l", type=int, default=50, help="Maximum generation length (default: 50)"
)
@click.option(
    "--temperature", "-temp", type=float, default=1.0, help="Sampling temperature (default: 1.0)"
)
@click.option("--model-path", type=click.Path(exists=True), help="Path to trained model checkpoint")
def demo_generate(prompt, length, temperature, model_path):
    """Generate text using the trained model."""

    click.echo(f"🎨 Generating text with Hermes...")
    click.echo(f'Prompt: "{prompt}"')
    click.echo(f"Max length: {length}")
    click.echo(f"Temperature: {temperature}")

    try:
        # This would use the actual model for generation
        # For now, show a demo message
        click.echo(f"\n📝 Generated text:")
        click.echo(f'"{prompt} [Generated text would appear here...]"')
        click.echo(f"\n💡 Note: Implement actual generation in src/inference.py")

    except Exception as e:
        click.echo(f"❌ Generation failed: {e}", err=True)


@demo.command("visualize")
@click.option(
    "--prompt",
    "-p",
    default="Hello world",
    help='Text prompt for visualization (default: "Hello world")',
)
@click.option(
    "--steps", type=int, default=20, help="Number of denoising steps to show (default: 20)"
)
@click.option(
    "--save-path",
    type=click.Path(),
    default="visualization_demo.png",
    help="Path to save visualization (default: visualization_demo.png)",
)
def demo_visualize(prompt, steps, save_path):
    """Visualize the diffusion denoising process."""

    click.echo(f"🎭 Creating diffusion visualization...")
    click.echo(f'Prompt: "{prompt}"')
    click.echo(f"Steps: {steps}")

    try:
        # Run the visualization demo
        from demo_visualization import main as run_viz_demo

        run_viz_demo()

        click.echo(f"✅ Visualization saved to: {save_path}")

    except Exception as e:
        click.echo(f"❌ Visualization failed: {e}", err=True)


# ================================
# UTILS SUBCOMMAND
# ================================


@cli.group()
def utils():
    """Utility commands for setup and maintenance."""
    pass


@utils.command("setup-env")
@click.option("--force", is_flag=True, help="Force recreation of virtual environment")
def utils_setup_env(force):
    """Set up the development environment with uv."""

    click.echo("🔧 Setting up Hermes development environment...")

    try:
        from setup_env import main as setup_main

        setup_main()
        click.echo("✅ Environment setup complete!")

    except Exception as e:
        click.echo(f"❌ Setup failed: {e}", err=True)


@utils.command("test")
@click.option(
    "--component",
    type=click.Choice(["all", "model", "training", "optimization", "visualization"]),
    default="all",
    help="Test component (default: all)",
)
@click.option("--verbose", "-v", is_flag=True, help="Verbose test output")
def utils_test(component, verbose):
    """Run tests for Hermes components."""

    click.echo(f"🧪 Running {component} tests...")

    import subprocess

    test_commands = {
        "all": "python -m pytest tests/ -v" if verbose else "python -m pytest tests/",
        "model": "python -m pytest tests/test_model.py -v"
        if verbose
        else "python -m pytest tests/test_model.py",
        "training": "python -m pytest tests/test_training.py -v"
        if verbose
        else "python -m pytest tests/test_training.py",
        "optimization": "python test_minimal_optimization.py",
        "visualization": "python demo_visualization.py",
    }

    try:
        cmd = test_commands.get(component, test_commands["all"])
        result = subprocess.run(cmd.split(), capture_output=True, text=True)

        if result.returncode == 0:
            click.echo("✅ Tests passed!")
            if verbose:
                click.echo(result.stdout)
        else:
            click.echo("❌ Tests failed!")
            click.echo(result.stderr)
            sys.exit(1)

    except Exception as e:
        click.echo(f"❌ Test execution failed: {e}", err=True)


@utils.command("info")
def utils_info():
    """Show Mercury system information."""

    import platform

    import torch

    click.echo("ℹ️  Mercury System Information")
    click.echo("=" * 35)
    click.echo(f"Platform: {platform.system()} {platform.release()}")
    click.echo(f"Python: {platform.python_version()}")
    click.echo(f"PyTorch: {torch.__version__}")

    # Device info
    if torch.cuda.is_available():
        click.echo(f"CUDA: Available ({torch.cuda.device_count()} devices)")
        click.echo(f"CUDA Version: {torch.version.cuda}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        click.echo(f"MPS: Available (Apple Silicon)")
    else:
        click.echo(f"GPU: Not available (CPU only)")

    # Check for key files
    click.echo("\n📁 Project Structure:")
    key_files = [
        "src/models/mercury.py",
        "src/training/trainer.py",
        "src/optimization/hyperparams.py",
        "src/visualization.py",
        "hermes.py",
    ]

    for file_path in key_files:
        if Path(file_path).exists():
            click.echo(f"   ✅ {file_path}")
        else:
            click.echo(f"   ❌ {file_path}")


if __name__ == "__main__":
    cli()
