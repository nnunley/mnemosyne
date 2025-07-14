"""
Integrated Metrics for SEDD Training

Combines standard training metrics with sampling quality metrics,
providing a unified interface for MLflow and TensorBoard logging.
"""

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlflow
import torch
from torch import Tensor

from .metrics import MetricsCalculator
from .sampling_quality_metrics import SamplingQualityTracker, create_sampling_tracker

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None


class IntegratedMetricsTracker:
    """
    Unified metrics tracking for SEDD models combining training and sampling metrics.
    """

    def __init__(
        self,
        config: Dict,
        experiment_name: str = "sedd_training",
        mlflow_tracking_uri: Optional[str] = None,
        tensorboard_logdir: Optional[str] = None,
        log_frequency: int = 100,
        eval_frequency: int = 1000,
    ):
        """
        Initialize integrated metrics tracker.

        Args:
            config: Model/training configuration dict
            experiment_name: MLflow experiment name
            mlflow_tracking_uri: MLflow tracking server URI
            tensorboard_logdir: TensorBoard log directory
            log_frequency: How often to log training metrics
            eval_frequency: How often to evaluate sampling quality
        """
        self.config = config
        self.log_frequency = log_frequency
        self.eval_frequency = eval_frequency

        # Initialize standard metrics calculator
        self.metrics_calc = MetricsCalculator(
            vocab_size=config.get("vocab_size", 50257),
            ignore_index=config.get("ignore_index", -100),
            top_k_values=[1, 5, 10, 20],
        )

        # Initialize sampling quality tracker
        self.sampling_tracker = create_sampling_tracker(
            config,
            use_mlflow=mlflow_tracking_uri is not None,
            use_tensorboard=tensorboard_logdir is not None,
        )

        # MLflow setup
        if mlflow_tracking_uri:
            mlflow.set_tracking_uri(mlflow_tracking_uri)
            mlflow.set_experiment(experiment_name)
            self.mlflow_run = mlflow.start_run()

            # Log configuration
            mlflow.log_params(
                {
                    "model_type": config.get("model_type", "sedd"),
                    "vocab_size": config.get("vocab_size", 50257),
                    "hidden_size": config.get("hidden_size", 768),
                    "num_layers": config.get("num_layers", 12),
                    "timesteps": config.get("timesteps", 1000),
                    "batch_size": config.get("batch_size", 32),
                    "learning_rate": config.get("learning_rate", 3e-4),
                }
            )
        else:
            self.mlflow_run = None

        # TensorBoard setup
        if tensorboard_logdir and TENSORBOARD_AVAILABLE:
            self.tb_writer = SummaryWriter(tensorboard_logdir)
        else:
            self.tb_writer = None

        # Tracking state
        self.global_step = 0
        self.best_metrics = {
            "perplexity": float("inf"),
            "sampling_fidelity": 0.0,
            "denoising_accuracy": 0.0,
        }

    def update_training_metrics(
        self,
        logits: Tensor,
        targets: Tensor,
        loss: Tensor,
        learning_rate: float,
        grad_norm: Optional[float] = None,
    ):
        """Update training metrics and log if needed."""
        # Update metrics calculator
        self.metrics_calc.update(logits, targets, loss)

        # Log every N steps
        if self.global_step % self.log_frequency == 0:
            metrics = self.metrics_calc.compute()

            # Prepare metrics dict
            training_metrics = {
                "train/loss": loss.item(),
                "train/perplexity": metrics.perplexity,
                "train/accuracy": metrics.accuracy,
                "train/token_accuracy": metrics.token_accuracy,
                "train/sequence_accuracy": metrics.sequence_accuracy,
                "train/learning_rate": learning_rate,
            }

            # Add top-k accuracies
            for k, acc in metrics.top_k_accuracy.items():
                training_metrics[f"train/top_{k}_accuracy"] = acc

            # Add gradient norm if available
            if grad_norm is not None:
                training_metrics["train/grad_norm"] = grad_norm

            # Log to MLflow
            if self.mlflow_run:
                mlflow.log_metrics(training_metrics, step=self.global_step)

            # Log to TensorBoard
            if self.tb_writer:
                for key, value in training_metrics.items():
                    self.tb_writer.add_scalar(key, value, self.global_step)

            # Update best metrics
            if metrics.perplexity < self.best_metrics["perplexity"]:
                self.best_metrics["perplexity"] = metrics.perplexity
                if self.mlflow_run:
                    mlflow.log_metric("best/perplexity", metrics.perplexity, step=self.global_step)

            # Reset metrics calculator
            self.metrics_calc.reset()

    def evaluate_sampling_quality(
        self,
        model,
        sampler,
        num_samples: int = 16,
        seq_len: int = 128,
        reference_batch: Optional[Tuple[Tensor, Tensor]] = None,
    ):
        """Evaluate sampling quality with comprehensive metrics."""
        if self.global_step % self.eval_frequency != 0:
            return

        model.eval()
        device = next(model.parameters()).device

        with torch.no_grad():
            # Time the sampling process
            start_time = time.time()

            # Generate samples with trajectory
            samples, trajectory = sampler.sample(
                batch_size=num_samples, seq_len=seq_len, device=device, return_trajectory=True
            )

            sampling_time = time.time() - start_time

            # Get reference samples if provided
            reference_samples = None
            if reference_batch is not None:
                reference_samples = reference_batch[1][:num_samples, :seq_len]

            # Compute sampling metrics
            sampling_metrics = self.sampling_tracker.compute_sampling_metrics(
                generated_samples=samples,
                reference_samples=reference_samples,
                sampling_trajectory=trajectory,
                sampling_time=sampling_time,
            )

            # Log metrics
            self.sampling_tracker.log_metrics(
                sampling_metrics,
                step=self.global_step,
                additional_metrics={
                    "eval/num_samples": num_samples,
                    "eval/seq_len": seq_len,
                },
            )

            # Update best metrics
            if sampling_metrics.sampling_fidelity > self.best_metrics["sampling_fidelity"]:
                self.best_metrics["sampling_fidelity"] = sampling_metrics.sampling_fidelity
                if self.mlflow_run:
                    mlflow.log_metric(
                        "best/sampling_fidelity",
                        sampling_metrics.sampling_fidelity,
                        step=self.global_step,
                    )

            if sampling_metrics.denoising_accuracy > self.best_metrics["denoising_accuracy"]:
                self.best_metrics["denoising_accuracy"] = sampling_metrics.denoising_accuracy
                if self.mlflow_run:
                    mlflow.log_metric(
                        "best/denoising_accuracy",
                        sampling_metrics.denoising_accuracy,
                        step=self.global_step,
                    )

            # Create and log visualization
            if self.global_step % (self.eval_frequency * 5) == 0:  # Less frequent
                fig = self.sampling_tracker.create_sampling_visualization(
                    sampling_metrics,
                    log_to_mlflow=self.mlflow_run is not None,
                    step=self.global_step,
                )

                if self.tb_writer:
                    self.tb_writer.add_figure("sampling_quality", fig, self.global_step)

                # Close figure to free memory
                import matplotlib.pyplot as plt

                plt.close(fig)

        model.train()

    def log_generated_examples(
        self,
        model,
        sampler,
        prompts: List[str],
        tokenizer,
        max_length: int = 128,
    ):
        """Log generated text examples."""
        model.eval()
        device = next(model.parameters()).device

        with torch.no_grad():
            examples = []

            for prompt in prompts:
                # Tokenize prompt
                prompt_tokens = tokenizer.encode(prompt, return_tensors="pt").to(device)
                prompt_len = prompt_tokens.shape[1]

                # Pad or truncate to max_length
                if prompt_len < max_length:
                    # Generate continuation
                    noise = torch.randint(
                        0, self.config["vocab_size"], (1, max_length - prompt_len), device=device
                    )
                    input_tokens = torch.cat([prompt_tokens, noise], dim=1)

                    # Create mask for conditional generation
                    mask = torch.zeros(1, max_length, dtype=torch.bool, device=device)
                    mask[:, prompt_len:] = True

                    # Generate
                    generated = sampler.sample_conditional(
                        condition=input_tokens, mask=mask, device=device
                    )
                else:
                    generated = prompt_tokens[:, :max_length]

                # Decode
                generated_text = tokenizer.decode(generated[0], skip_special_tokens=True)

                examples.append(
                    {
                        "prompt": prompt,
                        "generated": generated_text,
                        "prompt_len": prompt_len,
                    }
                )

            # Log examples to MLflow
            if self.mlflow_run and examples:
                import json

                examples_json = json.dumps(examples, indent=2)

                # Save as artifact
                examples_path = f"examples_step_{self.global_step}.json"
                with open(examples_path, "w") as f:
                    f.write(examples_json)

                mlflow.log_artifact(examples_path, "generated_examples")
                Path(examples_path).unlink()  # Clean up

                # Log example count
                mlflow.log_metric("eval/num_examples", len(examples), step=self.global_step)

        model.train()

    def log_checkpoint_metrics(
        self,
        model,
        optimizer,
        epoch: int,
        checkpoint_path: str,
    ):
        """Log metrics when saving a checkpoint."""
        checkpoint_size_mb = Path(checkpoint_path).stat().st_size / (1024 * 1024)

        checkpoint_metrics = {
            "checkpoint/epoch": epoch,
            "checkpoint/step": self.global_step,
            "checkpoint/size_mb": checkpoint_size_mb,
            "checkpoint/learning_rate": optimizer.param_groups[0]["lr"],
        }

        # Add best metrics
        for key, value in self.best_metrics.items():
            checkpoint_metrics[f"checkpoint/best_{key}"] = value

        # Log to MLflow
        if self.mlflow_run:
            mlflow.log_metrics(checkpoint_metrics, step=self.global_step)
            mlflow.log_artifact(checkpoint_path, "checkpoints")

        # Log to TensorBoard
        if self.tb_writer:
            for key, value in checkpoint_metrics.items():
                self.tb_writer.add_scalar(key, value, self.global_step)

    def step(self):
        """Increment global step counter."""
        self.global_step += 1

    def close(self):
        """Close all logging resources."""
        # Close MLflow run
        if self.mlflow_run:
            mlflow.end_run()

        # Close TensorBoard writer
        if self.tb_writer:
            self.tb_writer.close()

        # Close sampling tracker
        self.sampling_tracker.close()

    def __enter__(self):
        """Context manager support."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager cleanup."""
        self.close()


# Example usage in training loop
def example_training_loop():
    """Example of how to use integrated metrics in training."""
    import torch.nn as nn
    from torch.optim import Adam

    # Config
    config = {
        "vocab_size": 50257,
        "hidden_size": 768,
        "num_layers": 12,
        "timesteps": 1000,
        "batch_size": 32,
        "learning_rate": 3e-4,
    }

    # Initialize tracker
    with IntegratedMetricsTracker(
        config,
        experiment_name="sedd_example",
        mlflow_tracking_uri="http://localhost:5000",
        tensorboard_logdir="./logs",
        log_frequency=100,
        eval_frequency=1000,
    ) as tracker:
        # Dummy model and optimizer
        model = nn.Linear(config["vocab_size"], config["vocab_size"])
        optimizer = Adam(model.parameters(), lr=config["learning_rate"])
        sampler = None  # Would be actual SEDD sampler

        # Training loop
        for step in range(10000):
            # Dummy data
            batch_size = config["batch_size"]
            seq_len = 128
            logits = torch.randn(batch_size, seq_len, config["vocab_size"])
            targets = torch.randint(0, config["vocab_size"], (batch_size, seq_len))
            loss = torch.randn(1)

            # Update training metrics
            tracker.update_training_metrics(
                logits=logits,
                targets=targets,
                loss=loss,
                learning_rate=optimizer.param_groups[0]["lr"],
                grad_norm=1.0,
            )

            # Evaluate sampling quality periodically
            if sampler is not None:
                tracker.evaluate_sampling_quality(
                    model=model,
                    sampler=sampler,
                    num_samples=16,
                    seq_len=128,
                )

            # Log examples occasionally
            if step % 5000 == 0 and sampler is not None:
                prompts = [
                    "The quick brown",
                    "Machine learning is",
                    "In the beginning",
                ]
                # tracker.log_generated_examples(
                #     model, sampler, prompts, tokenizer
                # )

            # Save checkpoint
            if step % 10000 == 0:
                checkpoint_path = f"checkpoint_step_{step}.pt"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "step": step,
                    },
                    checkpoint_path,
                )

                tracker.log_checkpoint_metrics(
                    model=model,
                    optimizer=optimizer,
                    epoch=step // 1000,
                    checkpoint_path=checkpoint_path,
                )

            tracker.step()

    print("Training complete!")


if __name__ == "__main__":
    # Run example
    example_training_loop()
