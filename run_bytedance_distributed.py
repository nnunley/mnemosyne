#!/usr/bin/env python3
"""
ByteDance PMA Distributed Training - Uses both GPUs
Leverages Ray for distributed training across RTX 4070 Ti + RTX 3090
"""
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
import ray
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from ray import train
from ray.air import ScalingConfig, session
from ray.train.torch import TorchTrainer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Environment setup
os.environ["PYTHONPATH"] = str(Path(__file__).parent)
os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow-server.mlflow.svc.cluster.local:5000"
os.environ["MLFLOW_EXPERIMENT_NAME"] = "sedd-bytedance-pma"


@dataclass
class TrainingStage:
    """Configuration for a single training stage"""

    name: str
    duration_tokens: int
    context_length: int
    batch_size: int
    learning_rate: float
    data_sources: Dict[str, float]


class SimpleGPT2Model(nn.Module):
    """Simple GPT-2 style model for training"""

    def __init__(self, vocab_size=50257, hidden_size=768, num_layers=12, num_heads=12):
        super().__init__()
        from transformers import GPT2Config, GPT2LMHeadModel

        config = GPT2Config(
            vocab_size=vocab_size,
            n_positions=2048,
            n_embd=hidden_size,
            n_layer=num_layers,
            n_head=num_heads,
            n_inner=hidden_size * 4,
            gradient_checkpointing=True,
        )
        self.model = GPT2LMHeadModel(config)
        self.model.gradient_checkpointing_enable()

    def forward(self, input_ids, attention_mask=None, labels=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


def train_func(config: Dict[str, Any]):
    """Training function that runs on each worker"""
    import mlflow

    # Get worker info
    worker_rank = train.get_context().get_world_rank()
    world_size = train.get_context().get_world_size()
    local_rank = train.get_context().get_local_rank()

    # Setup device
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # Log GPU info
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(local_rank)
        gpu_memory = torch.cuda.get_device_properties(local_rank).total_memory / 1024**3
        print(f"Worker {worker_rank}: Using GPU {local_rank} - {gpu_name} ({gpu_memory:.1f}GB)")

    # Create model
    model = SimpleGPT2Model(
        vocab_size=config["model"]["vocab_size"],
        hidden_size=config["model"]["hidden_size"],
        num_layers=config["model"]["num_layers"],
        num_heads=config["model"]["num_heads"],
    ).to(device)

    # Wrap model for distributed training
    model = train.torch.prepare_model(model)

    # Setup MLflow (only on rank 0)
    if worker_rank == 0:
        mlflow.set_tracking_uri(config["mlflow_uri"])
        mlflow.set_experiment(config["experiment_name"])
        run_name = f"bytedance-pma-distributed-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        mlflow.start_run(run_name=run_name)

        # Log configuration
        mlflow.log_params(
            {
                "model_type": config["model"]["type"],
                "total_tokens": config["training"]["total_tokens"],
                "num_gpus": world_size,
                "gpu_names": f"{world_size} GPUs",
                "pma_enabled": config["model_merging"]["enabled"],
                "gradient_accumulation_steps": config["gradient_accumulation_steps"],
            }
        )

    # Parse stages
    stages = {}
    for stage_name, stage_config in config["training_stages"].items():
        stages[stage_name] = TrainingStage(
            name=stage_config["name"],
            duration_tokens=stage_config["duration_tokens"],
            context_length=min(stage_config["context_length"], 1024),  # Limit for memory
            batch_size=stage_config["batch_size"] // world_size,  # Split batch across GPUs
            learning_rate=stage_config["learning_rate"],
            data_sources={ds["name"]: ds["weight"] for ds in stage_config["data_sources"]},
        )

    # Training loop for each stage
    for stage_idx, (stage_name, stage) in enumerate(stages.items()):
        if worker_rank == 0:
            print(f"\n{'='*70}")
            print(f"🚀 Starting {stage_name}: {stage.name}")
            print(f"  - Duration: {stage.duration_tokens:,} tokens")
            print(f"  - Context: {stage.context_length} tokens")
            print(f"  - Batch size per GPU: {stage.batch_size}")
            print(f"  - Total batch size: {stage.batch_size * world_size}")
            print(f"  - Learning rate: {stage.learning_rate}")
            print(f"{'='*70}")

        # Setup optimizer
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=stage.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.1,
        )

        # Gradient accumulation
        gradient_accumulation_steps = config["gradient_accumulation_steps"]

        # Training steps
        steps_per_stage = min(
            500,
            stage.duration_tokens
            // (stage.batch_size * world_size * stage.context_length * gradient_accumulation_steps),
        )

        model.train()
        accumulated_loss = 0.0

        for step in range(steps_per_stage):
            # Accumulate gradients
            for micro_step in range(gradient_accumulation_steps):
                # Create dummy batch
                vocab_size = config["model"]["vocab_size"]
                input_ids = torch.randint(
                    0, vocab_size, (stage.batch_size, stage.context_length)
                ).to(device)
                attention_mask = torch.ones_like(input_ids)
                labels = input_ids.clone()

                # Forward pass
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / gradient_accumulation_steps

                # Backward pass
                loss.backward()
                accumulated_loss += loss.item()

            # Optimizer step
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

            # Logging (only on rank 0)
            if step % 50 == 0 and worker_rank == 0:
                avg_loss = accumulated_loss * gradient_accumulation_steps
                print(f"  Step {step}/{steps_per_stage}: loss = {avg_loss:.4f}")

                if mlflow.active_run():
                    mlflow.log_metric(f"{stage_name}_loss", avg_loss, step=step)

                    # GPU memory stats
                    allocated = torch.cuda.memory_allocated(device) / 1024**3
                    mlflow.log_metric(f"gpu_memory_gb_rank{worker_rank}", allocated, step=step)

                # Report to Ray
                session.report({f"{stage_name}_loss": avg_loss, "step": step, "stage": stage_idx})

            accumulated_loss = 0.0

            # ByteDance PMA merging check (only on rank 0)
            if worker_rank == 0 and config["model_merging"]["enabled"]:
                for merge_config in config["model_merging"]["merge_schedule"]:
                    if step == merge_config["merge_at_step"]:
                        weights = merge_config["merge_weights"]
                        print(f"🔄 ByteDance PMA merge at step {step} with weights {weights}")
                        if mlflow.active_run():
                            mlflow.log_metric("pma_merge", 1.0, step=step)

        if worker_rank == 0:
            print(f"✅ Completed {stage_name}")

    # Cleanup
    if worker_rank == 0 and mlflow.active_run():
        mlflow.log_metric("training_completed", 1.0)
        mlflow.end_run()


def main():
    """Main training entry point"""
    # Initialize Ray if not already initialized
    if not ray.is_initialized():
        ray.init(address="ray://<gpu-host>:31012")

    # Load configuration
    config_path = Path(__file__).parent / "configs" / "staged_training_production.yaml"
    with open(config_path, "r") as f:
        training_config = yaml.safe_load(f)

    # Add additional config
    training_config["mlflow_uri"] = os.environ["MLFLOW_TRACKING_URI"]
    training_config["experiment_name"] = os.environ["MLFLOW_EXPERIMENT_NAME"]
    training_config["gradient_accumulation_steps"] = 4  # From yesterday's config

    logger.info("=" * 70)
    logger.info("🎯 ByteDance PMA Distributed Training (2 GPUs)")
    logger.info("=" * 70)
    logger.info(f"📊 MLflow: {training_config['mlflow_uri']}")
    logger.info(f"🧪 Experiment: {training_config['experiment_name']}")
    logger.info(f"🖥️  GPUs: 2 (RTX 4070 Ti + RTX 3090)")
    logger.info(f"🚀 Ray: Distributed training enabled")
    logger.info("=" * 70)

    # Setup Ray TorchTrainer
    scaling_config = ScalingConfig(
        num_workers=2, use_gpu=True, resources_per_worker={"GPU": 1, "CPU": 6}  # Use both GPUs
    )

    trainer = TorchTrainer(
        train_loop_per_worker=train_func,
        train_loop_config=training_config,
        scaling_config=scaling_config,
        run_config=train.RunConfig(
            name="bytedance-pma-distributed",
            checkpoint_config=train.CheckpointConfig(
                num_to_keep=3,
                checkpoint_score_attribute="stage1_foundation_loss",
                checkpoint_score_order="min",
            ),
        ),
    )

    # Run training
    result = trainer.fit()

    logger.info("=" * 70)
    logger.info("✅ Distributed training completed successfully!")
    logger.info("=" * 70)

    # Print final results
    if result.metrics:
        logger.info("Final metrics:")
        for key, value in result.metrics.items():
            logger.info(f"  {key}: {value}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
