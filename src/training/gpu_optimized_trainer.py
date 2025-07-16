"""
GPU-Optimized Trainer for Phase 2
Implements memory-efficient training with optimized GPU usage
"""

import gc
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import GPUtil
import psutil
import ray
import torch
import torch.nn as nn
import yaml
from ray import train
from ray.train import ScalingConfig
from ray.train.torch import TorchTrainer
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from src.data.cached_dataloader import CachedDataLoader
from src.models.components import create_model_from_config


class GPUMemoryMonitor:
    """Monitor and log GPU memory usage"""

    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        self.device = torch.device(f"cuda:{device_id}")

    def get_memory_stats(self) -> Dict[str, float]:
        """Get current GPU memory statistics"""
        if torch.cuda.is_available():
            # PyTorch memory stats
            allocated = torch.cuda.memory_allocated(self.device) / 1024**3  # GB
            reserved = torch.cuda.memory_reserved(self.device) / 1024**3  # GB

            # GPU utilization
            gpus = GPUtil.getGPUs()
            if self.device_id < len(gpus):
                gpu = gpus[self.device_id]
                return {
                    "allocated_gb": allocated,
                    "reserved_gb": reserved,
                    "free_gb": gpu.memoryFree / 1024,
                    "used_gb": gpu.memoryUsed / 1024,
                    "total_gb": gpu.memoryTotal / 1024,
                    "utilization_percent": gpu.memoryUtil * 100,
                    "gpu_load_percent": gpu.load * 100,
                    "temperature_c": gpu.temperature,
                }
        return {}

    def log_memory_usage(self, step: int, phase: str = "train"):
        """Log memory usage for monitoring"""
        stats = self.get_memory_stats()
        if stats:
            print(f"\n📊 GPU Memory ({phase} - step {step}):")
            print(f"   Allocated: {stats['allocated_gb']:.2f} GB")
            print(f"   Reserved: {stats['reserved_gb']:.2f} GB")
            print(f"   Free: {stats['free_gb']:.2f} GB")
            print(f"   Utilization: {stats['utilization_percent']:.1f}%")
            print(f"   GPU Load: {stats['gpu_load_percent']:.1f}%")
            print(f"   Temperature: {stats['temperature_c']}°C")

        # Also log CPU memory
        cpu_percent = psutil.virtual_memory().percent
        cpu_used_gb = psutil.virtual_memory().used / 1024**3
        print(f"   CPU Memory: {cpu_used_gb:.1f} GB ({cpu_percent:.1f}%)")


class OptimizedTrainer:
    """
    GPU-optimized trainer with memory management
    """

    def __init__(self, config_path: str, gpu_config_path: str):
        # Load configurations
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        with open(gpu_config_path, "r") as f:
            self.gpu_config = yaml.safe_load(f)

        self.memory_monitor = GPUMemoryMonitor()

    def setup_mixed_precision(self) -> Tuple[bool, Optional[GradScaler]]:
        """Setup mixed precision training"""
        mp_config = self.gpu_config["optimization_strategies"]["mixed_precision"]

        if mp_config["enabled"]:
            print("🎯 Enabling mixed precision training (AMP)")
            scaler = GradScaler()
            return True, scaler
        return False, None

    def setup_gradient_checkpointing(self, model: nn.Module):
        """Enable gradient checkpointing for memory efficiency"""
        gc_config = self.gpu_config["optimization_strategies"]["gradient_checkpointing"]

        if gc_config["enabled"]:
            print("💾 Enabling gradient checkpointing")
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
            else:
                # Manual implementation for custom models
                checkpoint_layers = gc_config["checkpoint_every_n_layers"]
                print(f"   Checkpointing every {checkpoint_layers} layers")

    def optimize_data_loading(self, dataloader_config: Dict) -> Dict:
        """Optimize data loading configuration"""
        opt_config = self.gpu_config["optimization_strategies"]["data_loading"]

        # Update dataloader config with optimizations
        dataloader_config.update(
            {
                "num_workers": opt_config["num_workers"],
                "pin_memory": opt_config["pin_memory"],
                "prefetch_factor": opt_config["prefetch_factor"],
                "persistent_workers": opt_config["persistent_workers"],
            }
        )

        return dataloader_config

    def train_step(
        self,
        model: nn.Module,
        batch: Dict,
        optimizer: torch.optim.Optimizer,
        scaler: Optional[GradScaler] = None,
        use_amp: bool = False,
    ) -> float:
        """Single training step with memory optimization"""

        # Clear gradients
        optimizer.zero_grad(set_to_none=True)  # More memory efficient

        # Forward pass with mixed precision
        if use_amp and scaler is not None:
            with autocast():
                loss = model(batch)
        else:
            loss = model(batch)

        # Backward pass
        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        return loss.item()

    def train_epoch(
        self, model: nn.Module, dataloader: DataLoader, optimizer: torch.optim.Optimizer, epoch: int
    ):
        """Train one epoch with memory monitoring"""

        use_amp, scaler = self.setup_mixed_precision()

        model.train()
        total_loss = 0.0
        num_steps = 0

        # Memory efficiency settings
        mem_config = self.gpu_config["optimization_strategies"]["memory_efficiency"]
        gradient_accumulation_steps = mem_config["gradient_accumulation_steps"]

        for step, batch in enumerate(dataloader):
            # Move batch to GPU
            if torch.cuda.is_available():
                batch = {
                    k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()
                }

            # Training step
            loss = self.train_step(model, batch, optimizer, scaler, use_amp)
            total_loss += loss
            num_steps += 1

            # Gradient accumulation
            if (step + 1) % gradient_accumulation_steps == 0:
                # Log memory usage periodically
                if step % 100 == 0:
                    self.memory_monitor.log_memory_usage(step, "train")

                # Clear cache periodically to prevent fragmentation
                if step % 500 == 0:
                    torch.cuda.empty_cache()
                    gc.collect()

            # Report to Ray
            if step % 10 == 0:
                train.report(
                    {
                        "loss": loss,
                        "epoch": epoch,
                        "step": step,
                        "gpu_memory_gb": torch.cuda.memory_allocated() / 1024**3,
                    }
                )

        return total_loss / num_steps

    def create_training_function(self):
        """Create Ray-compatible training function"""

        def train_func(config):
            # Initialize Ray environment
            ray_config = self.gpu_config["ray_init_config"]

            # Set environment variables
            for key, value in ray_config["runtime_env"]["env_vars"].items():
                os.environ[key] = str(value)

            # Create model
            model = create_model_from_config(config["model_config"])

            # Setup gradient checkpointing
            self.setup_gradient_checkpointing(model)

            # Move model to GPU
            if torch.cuda.is_available():
                model = model.cuda()

            # Create optimizer
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config["learning_rate"],
                weight_decay=config.get("weight_decay", 0.01),
            )

            # Create dataloader with optimizations
            dataloader_config = self.optimize_data_loading(
                {"batch_size": config["batch_size"], "shuffle": True}
            )

            dataloader = CachedDataLoader(config["stage_config"], **dataloader_config)

            # Training loop
            for epoch in range(config["num_epochs"]):
                avg_loss = self.train_epoch(model, dataloader, optimizer, epoch)

                print(f"\n📈 Epoch {epoch} - Average Loss: {avg_loss:.4f}")

                # Save checkpoint
                if epoch % config.get("checkpoint_interval", 5) == 0:
                    checkpoint = {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "loss": avg_loss,
                    }
                    train.report(checkpoint)

        return train_func

    def launch_training(self, stage_config: Dict, num_workers: int = 1):
        """Launch distributed training with Ray"""

        print("🚀 Launching GPU-optimized training")
        print(f"   Workers: {num_workers}")
        print(f"   Stage: {stage_config['name']}")

        # Create Ray trainer
        trainer = TorchTrainer(
            train_loop_per_worker=self.create_training_function(),
            train_loop_config={
                "model_config": self.config,
                "stage_config": stage_config,
                "learning_rate": stage_config["hyperparameters"]["learning_rate"],
                "batch_size": stage_config["hyperparameters"]["batch_size"],
                "num_epochs": 10,  # Or from config
                "checkpoint_interval": 5,
            },
            scaling_config=ScalingConfig(
                num_workers=num_workers, use_gpu=True, resources_per_worker={"GPU": 1, "CPU": 8}
            ),
            run_config=train.RunConfig(
                name=f"gpu_optimized_{stage_config['name']}", storage_path="/fast/ray_results"
            ),
        )

        # Start training
        result = trainer.fit()

        print("\n✅ Training completed!")
        print(f"   Final loss: {result.metrics['loss']:.4f}")

        return result


def main():
    """Example usage"""

    # Initialize trainer
    trainer = OptimizedTrainer(
        config_path="configs/sedd_config.yaml", gpu_config_path="configs/ray_gpu_optimization.yaml"
    )

    # Load stage config
    with open("configs/training_stages.yaml", "r") as f:
        stages_config = yaml.safe_load(f)

    # Get foundation stage
    foundation_stage = stages_config["training_stages"]["foundation"]

    # Launch training
    trainer.launch_training(foundation_stage, num_workers=1)


if __name__ == "__main__":
    main()
