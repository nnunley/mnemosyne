#!/usr/bin/env python3
"""
ByteDance PMA Training with REAL DATA
Uses actual text datasets instead of random tokens
"""
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
import numpy as np
import torch
import torch.nn as nn
import yaml
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Environment setup
os.environ["PYTHONPATH"] = str(Path(__file__).parent)
os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow-server.mlflow.svc.cluster.local:5000"
os.environ["MLFLOW_EXPERIMENT_NAME"] = "sedd-bytedance-pma-real"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/transformers_cache"


@dataclass
class TrainingStage:
    """Configuration for a single training stage"""

    name: str
    duration_tokens: int
    context_length: int
    batch_size: int
    learning_rate: float
    data_sources: Dict[str, float]


class RealDataLoader:
    """Load real text data from HuggingFace datasets"""

    def __init__(self, tokenizer, max_length=1024):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def load_dataset_for_stage(self, stage: TrainingStage):
        """Load appropriate dataset based on stage"""
        # For now, use a simple dataset that's easy to load
        # In production, would use the data sources from stage config

        logger.info(f"Loading dataset for {stage.name}...")

        # Use WikiText-103 as a simple starting point
        dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train", streaming=True)

        # For production, would mix datasets based on stage.data_sources
        # e.g., combine fineweb, stack-v2, etc. with proper weights

        return dataset

    def create_dataloader(self, dataset, batch_size, max_steps=None):
        """Create a dataloader from the dataset"""

        def collate_batch(examples):
            # Tokenize texts
            texts = [ex["text"] for ex in examples if ex["text"].strip()]
            if not texts:
                # Return dummy batch if no valid texts
                return self._create_dummy_batch(batch_size)

            # Tokenize with proper padding and truncation
            encoding = self.tokenizer(
                texts,
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt",
            )

            # For language modeling, labels are the same as input_ids
            encoding["labels"] = encoding["input_ids"].clone()

            return encoding

        # Create an iterator that yields batches
        def batch_generator():
            batch = []
            count = 0
            for example in dataset:
                if example["text"].strip():  # Skip empty texts
                    batch.append(example)
                    if len(batch) == batch_size:
                        yield batch
                        batch = []
                        count += 1
                        if max_steps and count >= max_steps:
                            break
            if batch:  # Yield remaining items
                yield batch

        return batch_generator(), collate_batch

    def _create_dummy_batch(self, batch_size):
        """Fallback dummy batch"""
        input_ids = torch.randint(0, self.tokenizer.vocab_size, (batch_size, self.max_length))
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": input_ids.clone(),
        }


class ByteDancePMATrainer:
    """ByteDance PMA trainer with REAL data"""

    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load configuration
        with open(self.config_path, "r") as f:
            self.config = yaml.safe_load(f)

        # Initialize tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Initialize data loader
        self.data_loader = RealDataLoader(self.tokenizer, max_length=1024)

        # Parse training stages
        self.stages = self._parse_stages()

        # Initialize model
        self.model = self._create_model()
        self.model.to(self.device)

        # Set gradient accumulation
        self.gradient_accumulation_steps = 4

        # Setup MLflow
        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])

    def _parse_stages(self) -> Dict[str, TrainingStage]:
        """Parse training stages from config"""
        stages = {}
        for stage_name, stage_config in self.config["training_stages"].items():
            # Adjust batch size for memory
            stages[stage_name] = TrainingStage(
                name=stage_config["name"],
                duration_tokens=stage_config["duration_tokens"],
                context_length=min(stage_config["context_length"], 1024),
                batch_size=min(2, stage_config["batch_size"]),  # Small batch for memory
                learning_rate=stage_config["learning_rate"],
                data_sources={ds["name"]: ds["weight"] for ds in stage_config["data_sources"]},
            )
        return stages

    def _create_model(self) -> nn.Module:
        """Create model from config"""
        model_config = self.config["model"]

        config = GPT2Config(
            vocab_size=model_config["vocab_size"],
            n_positions=2048,
            n_embd=model_config["hidden_size"],
            n_layer=model_config["num_layers"],
            n_head=model_config["num_heads"],
            n_inner=model_config["hidden_size"] * 4,
            gradient_checkpointing=True,
        )

        model = GPT2LMHeadModel(config)
        model.gradient_checkpointing_enable()

        # Initialize weights properly
        model.apply(self._init_weights)

        return model

    def _init_weights(self, module):
        """Initialize weights like GPT-2"""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()

    def train_stage(self, stage_name: str, stage: TrainingStage):
        """Train a single stage with real data"""
        effective_batch_size = stage.batch_size * self.gradient_accumulation_steps
        logger.info(f"🚀 Starting {stage_name}: {stage.name}")
        logger.info(f"  - Duration: {stage.duration_tokens:,} tokens")
        logger.info(f"  - Context: {stage.context_length} tokens")
        logger.info(f"  - Batch size: {stage.batch_size} (effective: {effective_batch_size})")
        logger.info(f"  - Learning rate: {stage.learning_rate}")

        # Load dataset for this stage
        dataset = self.data_loader.load_dataset_for_stage(stage)

        # Calculate steps
        tokens_per_step = effective_batch_size * stage.context_length
        total_steps = min(500, stage.duration_tokens // tokens_per_step)  # Cap at 500 for demo

        # Create dataloader
        batch_generator, collate_fn = self.data_loader.create_dataloader(
            dataset, stage.batch_size, max_steps=total_steps
        )

        # Setup optimizer
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=stage.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.1,
        )

        # Training loop
        self.model.train()
        accumulated_loss = 0.0
        step = 0

        for batch_data in batch_generator:
            # Process batch through gradient accumulation steps
            for i in range(0, len(batch_data), stage.batch_size):
                mini_batch = batch_data[i : i + stage.batch_size]
                if not mini_batch:
                    continue

                # Collate and move to device
                batch = collate_fn(mini_batch)
                batch = {k: v.to(self.device) for k, v in batch.items()}

                # Forward pass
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
            if step % 10 == 0:
                avg_loss = accumulated_loss * self.gradient_accumulation_steps
                perplexity = np.exp(min(avg_loss, 100))  # Cap to avoid overflow
                logger.info(
                    f"  Step {step}/{total_steps}: loss = {avg_loss:.4f}, perplexity = {perplexity:.2f}"
                )

                mlflow.log_metrics(
                    {
                        f"{stage_name}_loss": avg_loss,
                        f"{stage_name}_perplexity": perplexity,
                    },
                    step=step,
                )

                # GPU memory stats
                if torch.cuda.is_available():
                    allocated = torch.cuda.memory_allocated() / 1024**3
                    logger.info(f"  GPU Memory: {allocated:.1f}GB")

            accumulated_loss = 0.0
            step += 1

            if step >= total_steps:
                break

        logger.info(f"✅ Completed {stage_name}")

    def train(self):
        """Run full multi-stage training"""
        run_name = f"bytedance-pma-real-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

        with mlflow.start_run(run_name=run_name):
            # Log configuration
            mlflow.log_params(
                {
                    "model_type": self.config["model"]["type"],
                    "model_params": sum(p.numel() for p in self.model.parameters()),
                    "vocab_size": self.config["model"]["vocab_size"],
                    "hidden_size": self.config["model"]["hidden_size"],
                    "num_layers": self.config["model"]["num_layers"],
                    "dataset": "wikitext-103",
                    "gradient_accumulation_steps": self.gradient_accumulation_steps,
                    "gpu_name": torch.cuda.get_device_name(0)
                    if torch.cuda.is_available()
                    else "CPU",
                }
            )

            # Train each stage
            logger.info("=" * 70)
            logger.info("🎯 ByteDance PMA Training with REAL DATA")
            logger.info("=" * 70)
            logger.info(f"📊 MLflow: {os.environ['MLFLOW_TRACKING_URI']}")
            logger.info(f"🧪 Experiment: {os.environ['MLFLOW_EXPERIMENT_NAME']}")
            logger.info(f"🖥️  Device: {self.device}")
            if torch.cuda.is_available():
                logger.info(f"🔥 GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"📚 Total parameters: {sum(p.numel() for p in self.model.parameters()):,}")
            logger.info(f"📖 Dataset: WikiText-103 (real text!)")
            logger.info("=" * 70)

            # Execute first stage only for demo
            # In production, would run all stages
            first_stage_name = list(self.stages.keys())[0]
            self.train_stage(first_stage_name, self.stages[first_stage_name])

            logger.info("=" * 70)
            logger.info("✅ Training completed!")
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
