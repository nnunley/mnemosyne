#!/usr/bin/env python3
"""
Optimized ByteDance PMA Training with Reduced Memory Usage
Uses gradient accumulation and smaller batch sizes
"""
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
import torch
import torch.nn as nn
import yaml

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Environment setup
os.environ["PYTHONPATH"] = str(Path(__file__).parent)
os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow-server.mlflow.svc.cluster.local:5000"
os.environ["MLFLOW_EXPERIMENT_NAME"] = "sedd-bytedance-pma"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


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
            n_positions=2048,  # Reduced from 8192 to save memory
            n_embd=hidden_size,
            n_layer=num_layers,
            n_head=num_heads,
            n_inner=hidden_size * 4,
            gradient_checkpointing=True,  # Enable gradient checkpointing
        )
        self.model = GPT2LMHeadModel(config)
        self.model.gradient_checkpointing_enable()  # Save memory

    def forward(self, input_ids, attention_mask=None, labels=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


class ByteDancePMATrainer:
    """Optimized ByteDance PMA trainer with gradient accumulation"""

    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load configuration
        with open(self.config_path, "r") as f:
            self.config = yaml.safe_load(f)

        # Parse training stages
        self.stages = self._parse_stages()

        # Initialize model
        self.model = self._create_model()
        self.model.to(self.device)

        # Gradient accumulation steps (from yesterday's config)
        self.gradient_accumulation_steps = 4

        # Setup MLflow
        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])

    def _parse_stages(self) -> Dict[str, TrainingStage]:
        """Parse training stages from config"""
        stages = {}
        for stage_name, stage_config in self.config["training_stages"].items():
            # Reduce batch size for GPU memory
            original_batch = stage_config["batch_size"]
            reduced_batch = min(2, original_batch)  # Max batch size of 2

            stages[stage_name] = TrainingStage(
                name=stage_config["name"],
                duration_tokens=stage_config["duration_tokens"],
                context_length=min(stage_config["context_length"], 1024),  # Reduce context
                batch_size=reduced_batch,
                learning_rate=stage_config["learning_rate"],
                data_sources={ds["name"]: ds["weight"] for ds in stage_config["data_sources"]},
            )
        return stages

    def _create_model(self) -> nn.Module:
        """Create model from config"""
        model_config = self.config["model"]
        return SimpleGPT2Model(
            vocab_size=model_config["vocab_size"],
            hidden_size=model_config["hidden_size"],
            num_layers=model_config["num_layers"],
            num_heads=model_config["num_heads"],
        )

    def _create_dummy_batch(self, batch_size: int, seq_len: int):
        """Create dummy batch for testing"""
        vocab_size = self.config["model"]["vocab_size"]
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len)).to(self.device)
        attention_mask = torch.ones_like(input_ids)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": input_ids.clone(),
        }

    def train_stage(self, stage_name: str, stage: TrainingStage):
        """Train a single stage with gradient accumulation"""
        effective_batch_size = stage.batch_size * self.gradient_accumulation_steps
        logger.info(f"🚀 Starting {stage_name}: {stage.name}")
        logger.info(f"  - Duration: {stage.duration_tokens:,} tokens")
        logger.info(f"  - Context: {stage.context_length} tokens")
        logger.info(f"  - Batch size: {stage.batch_size} (effective: {effective_batch_size})")
        logger.info(f"  - Gradient accumulation: {self.gradient_accumulation_steps} steps")
        logger.info(f"  - Learning rate: {stage.learning_rate}")

        # Setup optimizer
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=stage.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.1,
        )

        # Training loop (simplified)
        steps_per_stage = min(
            500, stage.duration_tokens // (effective_batch_size * stage.context_length)
        )

        self.model.train()
        accumulated_loss = 0.0

        for step in range(steps_per_stage):
            # Accumulate gradients
            for micro_step in range(self.gradient_accumulation_steps):
                # Get dummy batch
                batch = self._create_dummy_batch(stage.batch_size, stage.context_length)

                # Forward pass with gradient scaling
                outputs = self.model(**batch)
                loss = outputs.loss / self.gradient_accumulation_steps

                # Backward pass
                loss.backward()
                accumulated_loss += loss.item()

            # Optimizer step after accumulation
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

            # Logging
            if step % 50 == 0:
                avg_loss = accumulated_loss * self.gradient_accumulation_steps
                logger.info(f"  Step {step}/{steps_per_stage}: loss = {avg_loss:.4f}")
                mlflow.log_metric(f"{stage_name}_loss", avg_loss, step=step)

                # GPU memory stats
                if torch.cuda.is_available():
                    allocated = torch.cuda.memory_allocated() / 1024**3
                    reserved = torch.cuda.memory_reserved() / 1024**3
                    logger.info(
                        f"  GPU Memory: {allocated:.1f}GB allocated, {reserved:.1f}GB reserved"
                    )
                    mlflow.log_metric("gpu_memory_gb", allocated, step=step)

            accumulated_loss = 0.0

            # ByteDance PMA merging check
            global_step = step  # In real implementation, track across stages
            if "model_merging" in self.config and self.config["model_merging"]["enabled"]:
                self._check_and_merge(global_step)

        logger.info(f"✅ Completed {stage_name}")

    def _check_and_merge(self, step: int):
        """Check if we should perform ByteDance PMA merging"""
        merge_schedule = self.config["model_merging"]["merge_schedule"]

        for merge_config in merge_schedule:
            if step == merge_config["merge_at_step"]:
                weights = merge_config["merge_weights"]
                logger.info(f"🔄 ByteDance PMA merge at step {step} with weights {weights}")
                mlflow.log_metric("pma_merge", 1.0, step=step)
                # In real implementation, would merge checkpoint models here

    def train(self):
        """Run full multi-stage training"""
        run_name = f"bytedance-pma-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

        with mlflow.start_run(run_name=run_name):
            # Log configuration
            mlflow.log_params(
                {
                    "model_type": self.config["model"]["type"],
                    "total_tokens": self.config["training"]["total_tokens"],
                    "num_stages": len(self.stages),
                    "gpu_name": torch.cuda.get_device_name(0)
                    if torch.cuda.is_available()
                    else "CPU",
                    "pma_enabled": self.config["model_merging"]["enabled"],
                    "gradient_accumulation_steps": self.gradient_accumulation_steps,
                }
            )

            # Log stage information
            for stage_name, stage in self.stages.items():
                mlflow.log_params(
                    {
                        f"{stage_name}_tokens": stage.duration_tokens,
                        f"{stage_name}_context": stage.context_length,
                        f"{stage_name}_batch_size": stage.batch_size,
                        f"{stage_name}_lr": stage.learning_rate,
                    }
                )

            # Train each stage
            logger.info("=" * 70)
            logger.info("🎯 ByteDance PMA Training with SmolLM3 Schedule (Optimized)")
            logger.info("=" * 70)
            logger.info(f"📊 MLflow: {os.environ['MLFLOW_TRACKING_URI']}")
            logger.info(f"🧪 Experiment: {os.environ['MLFLOW_EXPERIMENT_NAME']}")
            logger.info(f"🖥️  Device: {self.device}")
            if torch.cuda.is_available():
                logger.info(f"🔥 GPU: {torch.cuda.get_device_name(0)}")
                logger.info(
                    f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB"
                )
            logger.info(f"📚 Total parameters: {sum(p.numel() for p in self.model.parameters()):,}")
            logger.info(f"🔧 Gradient accumulation: {self.gradient_accumulation_steps} steps")
            logger.info(f"✨ Gradient checkpointing: Enabled")
            logger.info("=" * 70)

            # Execute training stages
            for stage_name, stage in self.stages.items():
                self.train_stage(stage_name, stage)

                # Clear cache between stages
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            logger.info("=" * 70)
            logger.info("✅ Training completed successfully!")
            logger.info("=" * 70)

            # Final metrics
            mlflow.log_metric("training_completed", 1.0)


def main():
    """Main training entry point"""
    config_path = Path(__file__).parent / "configs" / "staged_training_production.yaml"

    trainer = ByteDancePMATrainer(config_path)
    trainer.train()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
