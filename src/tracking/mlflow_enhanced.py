"""
Enhanced MLflow Integration for Mnemosyne

Provides comprehensive experiment tracking including:
- Hyperparameter logging with nested organization
- Model architecture visualization
- Performance metrics and artifacts
- Efficiency benchmarks (MLA/MoE)
- Memory usage tracking
- Custom metrics for diffusion models
- Automated model versioning and registration
"""

import json
import pickle
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import GPUtil
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import psutil
import seaborn as sns
import torch
import torch.nn as nn
from mlflow.tracking import MlflowClient

from ..config.hyperparameters import MnemosyneHyperparams
from ..models.mnemosyne_model import MnemosyneWithDiffusion


class MnemosyneMLflowTracker:
    """Enhanced MLflow tracker for Mnemosyne experiments."""

    def __init__(
        self,
        experiment_name: str = "mnemosyne_experiments",
        tracking_uri: Optional[str] = None,
        run_name: Optional[str] = None,
    ):
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri or "http://<gpu-host>:30500"
        self.run_name = run_name
        self.client = MlflowClient(tracking_uri=self.tracking_uri)

        # Set tracking URI
        mlflow.set_tracking_uri(self.tracking_uri)

        # Create or get experiment
        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(experiment_name)
            else:
                experiment_id = experiment.experiment_id
            self.experiment_id = experiment_id
        except Exception as e:
            print(f"Warning: Could not connect to MLflow server: {e}")
            self.experiment_id = None

    def start_run(
        self, hyperparams: MnemosyneHyperparams, model: Optional[MnemosyneWithDiffusion] = None
    ) -> str:
        """Start MLflow run with comprehensive logging."""
        if self.experiment_id is None:
            print("Warning: MLflow not available, logging locally")
            return "local_run"

        # Start run
        run = mlflow.start_run(
            experiment_id=self.experiment_id,
            run_name=self.run_name or hyperparams.experiment.run_name,
        )

        # Log hyperparameters
        self._log_hyperparameters(hyperparams)

        # Log model architecture if provided
        if model is not None:
            self._log_model_architecture(model, hyperparams)

        # Log system info
        self._log_system_info()

        # Log git info if available
        self._log_git_info()

        return run.info.run_id

    def _log_hyperparameters(self, hyperparams: MnemosyneHyperparams):
        """Log all hyperparameters with organized structure."""
        # Log flat parameters for MLflow UI
        flat_params = hyperparams.to_flat_dict()

        # Split into chunks if too many parameters (MLflow limit)
        chunk_size = 100
        param_chunks = [
            dict(list(flat_params.items())[i : i + chunk_size])
            for i in range(0, len(flat_params), chunk_size)
        ]

        for i, chunk in enumerate(param_chunks):
            try:
                mlflow.log_params(chunk)
            except Exception as e:
                print(f"Warning: Could not log parameter chunk {i}: {e}")

        # Log structured hyperparameters as artifact
        hyperparams.save("hyperparams.yaml")
        mlflow.log_artifact("hyperparams.yaml", "config")
        Path("hyperparams.yaml").unlink()  # Clean up

        # Log tags
        for tag in hyperparams.experiment.tags:
            mlflow.set_tag(f"tag.{tag}", True)

        # Log experiment description
        if hyperparams.experiment.description:
            mlflow.set_tag("description", hyperparams.experiment.description)

    def _log_model_architecture(
        self, model: MnemosyneWithDiffusion, hyperparams: MnemosyneHyperparams
    ):
        """Log detailed model architecture information."""
        # Model summary
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Component-wise parameter breakdown
        model_params = sum(p.numel() for p in model.model.parameters())
        diffusion_params = sum(p.numel() for p in model.diffusion.parameters())

        architecture_info = {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "model_parameters": model_params,
            "diffusion_parameters": diffusion_params,
            "parameter_efficiency": trainable_params / total_params,
        }

        # Log architecture metrics
        mlflow.log_metrics(architecture_info)

        # Efficiency analysis
        if hyperparams.efficiency.use_mla or hyperparams.efficiency.use_moe:
            self._log_efficiency_analysis(model, hyperparams)

        # Memory analysis
        if hyperparams.memory.use_memory:
            self._log_memory_analysis(model, hyperparams)

        # Create architecture visualization
        self._create_architecture_plot(model, hyperparams)

    def _log_efficiency_analysis(
        self, model: MnemosyneWithDiffusion, hyperparams: MnemosyneHyperparams
    ):
        """Log efficiency optimization analysis."""
        efficient_layers = hyperparams.efficiency.efficient_layers or []
        total_layers = hyperparams.model.n_layers

        efficiency_metrics = {
            "efficiency.layers_count": len(efficient_layers),
            "efficiency.layers_percentage": len(efficient_layers) / total_layers * 100,
            "efficiency.mla_enabled": hyperparams.efficiency.use_mla,
            "efficiency.moe_enabled": hyperparams.efficiency.use_moe,
        }

        if hyperparams.efficiency.use_mla:
            compression_ratio = hyperparams.model.d_model / (
                hyperparams.efficiency.mla_latent_dim or 128
            )
            efficiency_metrics["efficiency.mla_compression_ratio"] = compression_ratio

        if hyperparams.efficiency.use_moe:
            expert_efficiency = (
                hyperparams.efficiency.moe_top_k / hyperparams.efficiency.moe_n_experts
            )
            efficiency_metrics["efficiency.moe_expert_utilization"] = expert_efficiency
            efficiency_metrics[
                "efficiency.moe_parameter_multiplier"
            ] = hyperparams.efficiency.moe_n_experts

        mlflow.log_metrics(efficiency_metrics)

    def _log_memory_analysis(
        self, model: MnemosyneWithDiffusion, hyperparams: MnemosyneHyperparams
    ):
        """Log memory system analysis."""
        memory_layers = hyperparams.memory.memory_layers or []
        total_layers = hyperparams.model.n_layers

        memory_metrics = {
            "memory.layers_count": len(memory_layers),
            "memory.layers_percentage": len(memory_layers) / total_layers * 100,
            "memory.max_memories": hyperparams.memory.max_memories,
            "memory.decay_rate": hyperparams.memory.memory_decay,
            "memory.learning_rate": hyperparams.memory.learning_rate_memory,
        }

        mlflow.log_metrics(memory_metrics)

    def _log_system_info(self):
        """Log system and hardware information."""
        # CPU info
        cpu_info = {
            "system.cpu_count": psutil.cpu_count(),
            "system.cpu_freq_max": psutil.cpu_freq().max if psutil.cpu_freq() else 0,
            "system.memory_total_gb": psutil.virtual_memory().total / (1024**3),
        }

        # GPU info
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu_info = {
                    "system.gpu_count": len(gpus),
                    "system.gpu_memory_total_gb": gpus[0].memoryTotal / 1024,
                    "system.gpu_name": gpus[0].name,
                }
                cpu_info.update(gpu_info)
        except:
            pass

        # PyTorch info
        pytorch_info = {
            "system.pytorch_version": torch.__version__,
            "system.cuda_available": torch.cuda.is_available(),
            "system.cuda_device_count": torch.cuda.device_count()
            if torch.cuda.is_available()
            else 0,
        }

        cpu_info.update(pytorch_info)
        mlflow.log_params(cpu_info)

    def _log_git_info(self):
        """Log git repository information if available."""
        try:
            import subprocess

            # Get git hash
            git_hash = (
                subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
                .decode()
                .strip()
            )

            # Get git branch
            git_branch = (
                subprocess.check_output(
                    ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL
                )
                .decode()
                .strip()
            )

            # Check for uncommitted changes
            git_status = (
                subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL)
                .decode()
                .strip()
            )

            git_info = {
                "git.hash": git_hash,
                "git.branch": git_branch,
                "git.uncommitted_changes": bool(git_status),
            }

            mlflow.log_params(git_info)

        except:
            pass  # Git not available or not in repository

    def _create_architecture_plot(
        self, model: MnemosyneWithDiffusion, hyperparams: MnemosyneHyperparams
    ):
        """Create and log architecture visualization."""
        try:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

            # 1. Parameter distribution pie chart
            param_breakdown = self._get_parameter_breakdown(model)
            ax1.pie(param_breakdown.values(), labels=param_breakdown.keys(), autopct="%1.1f%%")
            ax1.set_title("Parameter Distribution")

            # 2. Layer-wise parameter counts
            layer_params = self._get_layer_parameter_counts(model)
            ax2.bar(range(len(layer_params)), layer_params)
            ax2.set_title("Parameters per Layer")
            ax2.set_xlabel("Layer Index")
            ax2.set_ylabel("Parameters")

            # 3. Memory/Efficiency layer visualization
            layers = list(range(hyperparams.model.n_layers))
            layer_types = ["Standard"] * hyperparams.model.n_layers

            for i in hyperparams.memory.memory_layers or []:
                if i < len(layer_types):
                    layer_types[i] = "Memory"

            for i in hyperparams.efficiency.efficient_layers or []:
                if i < len(layer_types):
                    if layer_types[i] == "Memory":
                        layer_types[i] = "Memory+Efficient"
                    else:
                        layer_types[i] = "Efficient"

            type_colors = {
                "Standard": "lightblue",
                "Memory": "lightgreen",
                "Efficient": "orange",
                "Memory+Efficient": "red",
            }
            colors = [type_colors[t] for t in layer_types]

            ax3.bar(layers, [1] * len(layers), color=colors)
            ax3.set_title("Layer Types")
            ax3.set_xlabel("Layer Index")
            ax3.set_ylabel("Layer Type")
            ax3.legend(
                handles=[
                    plt.Rectangle((0, 0), 1, 1, color=c, label=l) for l, c in type_colors.items()
                ]
            )

            # 4. Model configuration summary
            config_text = f"""Model Configuration:
            Layers: {hyperparams.model.n_layers}
            Dimensions: {hyperparams.model.d_model}
            Heads: {hyperparams.model.n_heads}
            Memory: {hyperparams.memory.use_memory}
            MLA: {hyperparams.efficiency.use_mla}
            MoE: {hyperparams.efficiency.use_moe}
            Total Parameters: {sum(p.numel() for p in model.parameters()):,}
            """
            ax4.text(0.1, 0.5, config_text, fontsize=12, verticalalignment="center")
            ax4.set_xlim(0, 1)
            ax4.set_ylim(0, 1)
            ax4.axis("off")
            ax4.set_title("Configuration Summary")

            plt.tight_layout()
            plt.savefig("architecture.png", dpi=150, bbox_inches="tight")
            mlflow.log_artifact("architecture.png", "visualizations")
            plt.close()
            Path("architecture.png").unlink()

        except Exception as e:
            print(f"Warning: Could not create architecture plot: {e}")

    def _get_parameter_breakdown(self, model: MnemosyneWithDiffusion) -> Dict[str, int]:
        """Get parameter breakdown by component."""
        breakdown = {}

        # Token embedding
        breakdown["Token Embedding"] = model.model.token_embedding.weight.numel()

        # Timestep embedding
        breakdown["Timestep Embedding"] = sum(
            p.numel() for p in model.model.timestep_embedding.parameters()
        )

        # Transformer blocks
        breakdown["Transformer Blocks"] = sum(p.numel() for p in model.model.blocks.parameters())

        # Memory layers
        if hasattr(model.model, "memory_layers") and model.model.memory_layers:
            breakdown["Memory Layers"] = sum(
                p.numel() for p in model.model.memory_layers.parameters()
            )

        # Output layer
        breakdown["Output Layer"] = model.model.lm_head.weight.numel()

        # Diffusion components
        breakdown["Diffusion"] = sum(p.numel() for p in model.diffusion.parameters())

        return breakdown

    def _get_layer_parameter_counts(self, model: MnemosyneWithDiffusion) -> List[int]:
        """Get parameter count for each transformer layer."""
        layer_params = []
        for block in model.model.blocks:
            layer_params.append(sum(p.numel() for p in block.parameters()))
        return layer_params

    def log_training_metrics(
        self, metrics: Dict[str, float], step: int, system_metrics: bool = True
    ):
        """Log training metrics with optional system monitoring."""
        # Log training metrics
        mlflow.log_metrics(metrics, step=step)

        # Log system metrics if requested
        if system_metrics:
            self._log_system_metrics(step)

    def _log_system_metrics(self, step: int):
        """Log system resource usage."""
        try:
            # CPU and memory usage
            cpu_percent = psutil.cpu_percent()
            memory = psutil.virtual_memory()

            system_metrics = {
                "system.cpu_percent": cpu_percent,
                "system.memory_percent": memory.percent,
                "system.memory_available_gb": memory.available / (1024**3),
            }

            # GPU metrics
            try:
                gpus = GPUtil.getGPUs()
                if gpus:
                    gpu = gpus[0]  # Primary GPU
                    system_metrics.update(
                        {
                            "system.gpu_utilization": gpu.load * 100,
                            "system.gpu_memory_percent": gpu.memoryUtil * 100,
                            "system.gpu_memory_used_gb": gpu.memoryUsed / 1024,
                            "system.gpu_temperature": gpu.temperature,
                        }
                    )
            except:
                pass

            # PyTorch memory
            if torch.cuda.is_available():
                system_metrics.update(
                    {
                        "system.torch_memory_allocated_gb": torch.cuda.memory_allocated()
                        / (1024**3),
                        "system.torch_memory_cached_gb": torch.cuda.memory_reserved() / (1024**3),
                    }
                )

            mlflow.log_metrics(system_metrics, step=step)

        except Exception as e:
            pass  # Don't fail training if system monitoring fails

    def log_model_checkpoint(
        self,
        model: MnemosyneWithDiffusion,
        hyperparams: MnemosyneHyperparams,
        step: int,
        metrics: Dict[str, float],
    ):
        """Log model checkpoint with metadata."""
        try:
            # Save model
            model_path = f"model_step_{step}"

            # Log model using MLflow PyTorch integration
            mlflow.pytorch.log_model(
                model.state_dict(),
                model_path,
                registered_model_name=f"mnemosyne_{hyperparams.experiment.experiment_name}",
                metadata={
                    "step": step,
                    "metrics": metrics,
                    "architecture": "mnemosyne",
                    "phase": self._determine_phase(hyperparams),
                },
            )

            # Log checkpoint metrics
            checkpoint_metrics = {
                "checkpoint.step": step,
                "checkpoint.size_mb": self._get_model_size_mb(model),
            }
            checkpoint_metrics.update({f"checkpoint.{k}": v for k, v in metrics.items()})

            mlflow.log_metrics(checkpoint_metrics, step=step)

        except Exception as e:
            print(f"Warning: Could not log model checkpoint: {e}")

    def _determine_phase(self, hyperparams: MnemosyneHyperparams) -> str:
        """Determine model phase based on enabled features."""
        if hyperparams.memory.use_memory and hyperparams.efficiency.use_mla:
            return "phase3_full"
        elif hyperparams.efficiency.use_mla or hyperparams.efficiency.use_moe:
            return "phase3_efficiency"
        elif hyperparams.memory.use_memory:
            return "phase2_memory"
        else:
            return "phase1_baseline"

    def _get_model_size_mb(self, model: nn.Module) -> float:
        """Calculate model size in MB."""
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        return (param_size + buffer_size) / (1024 * 1024)

    def log_generation_examples(
        self, model: MnemosyneWithDiffusion, examples: List[Dict[str, str]], step: int
    ):
        """Log generation examples and quality metrics."""
        try:
            # Create generation examples artifact
            examples_data = {"step": step, "timestamp": time.time(), "examples": examples}

            # Save examples
            with open("generation_examples.json", "w") as f:
                json.dump(examples_data, f, indent=2)

            mlflow.log_artifact("generation_examples.json", "generations")
            Path("generation_examples.json").unlink()

            # Log generation metrics
            if examples:
                avg_length = np.mean([len(ex.get("generated", "").split()) for ex in examples])
                mlflow.log_metric("generation.avg_length", avg_length, step=step)
                mlflow.log_metric("generation.num_examples", len(examples), step=step)

        except Exception as e:
            print(f"Warning: Could not log generation examples: {e}")

    def end_run(self, status: str = "FINISHED"):
        """End MLflow run with final status."""
        try:
            mlflow.end_run(status=status)
        except:
            pass


# Convenience functions for common use cases
def setup_experiment_tracking(
    experiment_name: str,
    hyperparams: MnemosyneHyperparams,
    model: Optional[MnemosyneWithDiffusion] = None,
    tracking_uri: Optional[str] = None,
) -> MnemosyneMLflowTracker:
    """Set up complete experiment tracking for Mnemosyne."""
    tracker = MnemosyneMLflowTracker(experiment_name=experiment_name, tracking_uri=tracking_uri)

    tracker.start_run(hyperparams, model)
    return tracker


def log_hyperparameter_sweep(
    experiment_name: str,
    sweep_configs: List[MnemosyneHyperparams],
    tracking_uri: Optional[str] = None,
) -> List[str]:
    """Log multiple hyperparameter configurations for a sweep."""
    run_ids = []

    for config in sweep_configs:
        tracker = MnemosyneMLflowTracker(
            experiment_name=experiment_name,
            tracking_uri=tracking_uri,
            run_name=config.experiment.run_name,
        )

        run_id = tracker.start_run(config)
        run_ids.append(run_id)
        tracker.end_run()

    return run_ids


# Example usage
if __name__ == "__main__":
    from ..config.hyperparameters import get_full_hyperparams
    from ..models import MnemosyneWithDiffusion, get_mnemosyne_efficient_small

    print("Testing MLflow enhanced tracking...")

    # Test configuration
    hyperparams = get_full_hyperparams()

    # Test model (small for speed)
    model_config = get_mnemosyne_efficient_small()
    model_config.vocab_size = 1000
    model = MnemosyneWithDiffusion(model_config)

    # Test tracking
    tracker = setup_experiment_tracking(
        experiment_name="test_enhanced_tracking", hyperparams=hyperparams, model=model
    )

    # Simulate training metrics
    for step in range(5):
        metrics = {
            "train_loss": 6.5 - step * 0.1,
            "learning_rate": 3e-4 * (0.95**step),
            "grad_norm": 1.0 + np.random.normal(0, 0.1),
        }
        tracker.log_training_metrics(metrics, step)

    # Log generation examples
    examples = [
        {"prompt": "The quick brown", "generated": "fox jumps over the lazy dog"},
        {"prompt": "Machine learning is", "generated": "a powerful tool for data analysis"},
    ]
    tracker.log_generation_examples(model, examples, step=5)

    # End tracking
    tracker.end_run()

    print("✅ Enhanced MLflow tracking test complete!")
