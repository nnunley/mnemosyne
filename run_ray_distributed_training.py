#!/usr/bin/env python3
"""
ByteDance PMA Training - Ray Distributed Multi-GPU Version
Uses Ray's distributed training to span across multiple GPU workers
"""
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List

import mlflow
import numpy as np
import ray
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Environment setup
os.environ["HF_HOME"] = "/fast/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "/fast/transformers_cache"
os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow-server.mlflow.svc.cluster.local:5000"
os.environ["MLFLOW_EXPERIMENT_NAME"] = "sedd-bytedance-pma-ray-distributed"

# RAY DISTRIBUTED CONFIG
DISTRIBUTED_CONFIG = {
    "training_stages": {
        "stage1_foundation": {
            "name": "foundation",
            "duration_tokens": 200000,  # Larger for distributed training
            "context_length": 1024,
            "batch_size": 8,  # Per worker
            "learning_rate": 0.0003,
            "data_sources": [{"name": "wikitext-103", "weight": 1.0}],
        },
        "stage2_refinement": {
            "name": "refinement",
            "duration_tokens": 120000,
            "context_length": 1024,
            "batch_size": 8,  # Per worker
            "learning_rate": 0.0002,
            "data_sources": [{"name": "wikitext-103", "weight": 1.0}],
        },
        "stage3_specialization": {
            "name": "specialization",
            "duration_tokens": 80000,
            "context_length": 1024,
            "batch_size": 6,  # Per worker (memory safe)
            "learning_rate": 0.0001,
            "data_sources": [{"name": "wikitext-103", "weight": 1.0}],
        },
    },
    "model_merging": {
        "enabled": True,
        "merge_schedule": [
            {"merge_at_step": 50, "merge_weights": [0.6, 0.4]},
            {"merge_at_step": 100, "merge_weights": [0.7, 0.3]},
            {"merge_at_step": 150, "merge_weights": [0.8, 0.2]},
        ],
    },
    "training": {"gradient_accumulation_steps": 2},
    "model": {
        "type": "sedd",
        "vocab_size": 50257,
        "hidden_size": 768,
        "num_layers": 12,
        "num_heads": 12,
    },
    "distributed": {
        "num_workers": 2,  # Number of GPU workers to use
        "use_gpu": True,
        "backend": "nccl",  # NVIDIA Collective Communications Library
    },
}


@dataclass
class TrainingStage:
    name: str
    duration_tokens: int
    context_length: int
    batch_size: int
    learning_rate: float
    data_sources: Dict[str, float]


@ray.remote(num_gpus=1)
class DistributedWorker:
    """Ray actor representing a single GPU worker"""

    def __init__(self, worker_id: int, config: Dict):
        self.worker_id = worker_id
        self.config = config

        # Setup device
        if torch.cuda.is_available():
            self.device = torch.device("cuda:0")  # Each worker sees GPU 0 locally
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            logger.info(f"Worker {worker_id}: Using {gpu_name} ({gpu_memory:.1f} GB)")
        else:
            logger.error(f"Worker {worker_id}: No CUDA available!")
            self.device = torch.device("cpu")

        # Initialize tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Initialize model
        self.model = self._create_model()
        self.model.to(self.device)

        logger.info(f"Worker {worker_id}: Initialized successfully")

    def _create_model(self):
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
        def _init_weights(module):
            if isinstance(module, (nn.Linear, nn.Embedding)):
                module.weight.data.normal_(mean=0.0, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    module.bias.data.zero_()

        model.apply(_init_weights)
        return model

    def get_model_state(self):
        """Get current model state dict"""
        return self.model.state_dict()

    def set_model_state(self, state_dict):
        """Set model state dict"""
        self.model.load_state_dict(state_dict)

    def prepare_data_batch(self, stage: TrainingStage, batch_texts: List[str]):
        """Prepare a batch of data for training"""
        batch = []
        for text in batch_texts:
            if not text or len(text.strip()) < 50:
                continue

            try:
                tokens = self.tokenizer.encode(
                    text, truncation=True, max_length=stage.context_length, add_special_tokens=True
                )

                # Pad to exact length
                if len(tokens) < stage.context_length:
                    tokens = tokens + [self.tokenizer.pad_token_id] * (
                        stage.context_length - len(tokens)
                    )
                else:
                    tokens = tokens[: stage.context_length]

                batch.append(tokens)

                if len(batch) == stage.batch_size:
                    break

            except Exception:
                continue

        # Fill remaining batch slots if needed
        while len(batch) < stage.batch_size:
            padding_tokens = [self.tokenizer.pad_token_id] * stage.context_length
            batch.append(padding_tokens)

        # Convert to tensors
        input_ids = torch.tensor(batch, dtype=torch.long).to(self.device)
        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": input_ids.clone(),
        }

    def train_step(self, batch, optimizer_state, learning_rate):
        """Perform a single training step"""
        # Setup optimizer
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1
        )

        # Load optimizer state if provided
        if optimizer_state:
            optimizer.load_state_dict(optimizer_state)

        self.model.train()

        # Forward pass
        outputs = self.model(**batch)
        loss = outputs.loss

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        optimizer.step()

        return {
            "loss": loss.item(),
            "model_state": self.model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "gpu_memory": torch.cuda.memory_allocated() / 1024**3
            if torch.cuda.is_available()
            else 0,
        }


class RayDistributedTrainer:
    """Main trainer that coordinates Ray workers"""

    def __init__(self):
        self.config = DISTRIBUTED_CONFIG

        # Initialize Ray
        logger.info("Initializing Ray...")
        if not ray.is_initialized():
            ray.init(address="auto", ignore_reinit_error=True)

        # Get Ray cluster info
        cluster_resources = ray.cluster_resources()
        num_gpus = int(cluster_resources.get("GPU", 0))
        num_cpus = int(cluster_resources.get("CPU", 0))

        logger.info(f"Ray cluster: {num_cpus} CPUs, {num_gpus} GPUs available")

        if num_gpus < 2:
            logger.warning(f"Only {num_gpus} GPUs available, expected 2. Ray may need to scale up.")

        # Initialize workers
        self.num_workers = min(self.config["distributed"]["num_workers"], num_gpus)
        logger.info(f"Creating {self.num_workers} distributed workers...")

        self.workers = []
        for i in range(self.num_workers):
            worker = DistributedWorker.remote(i, self.config)
            self.workers.append(worker)

        # Wait for workers to initialize
        ray.get([worker.get_model_state.remote() for worker in self.workers])
        logger.info(f"✅ All {self.num_workers} workers initialized")

        # Initialize tokenizer for data loading
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Parse stages
        self.stages = self._parse_stages()

        # Setup MLflow
        try:
            mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
            mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])
            self.mlflow_enabled = True
            logger.info("MLflow tracking enabled")
        except Exception as e:
            logger.warning(f"MLflow setup failed: {e}")
            self.mlflow_enabled = False

        self.global_step = 0

    def _parse_stages(self):
        stages = {}
        for stage_name, stage_config in self.config["training_stages"].items():
            stages[stage_name] = TrainingStage(
                name=stage_config["name"],
                duration_tokens=stage_config["duration_tokens"],
                context_length=stage_config["context_length"],
                batch_size=stage_config["batch_size"],
                learning_rate=stage_config["learning_rate"],
                data_sources={ds["name"]: ds["weight"] for ds in stage_config["data_sources"]},
            )
        return stages

    def _load_dataset_texts(self, stage: TrainingStage, num_examples: int):
        """Load text examples from dataset"""
        logger.info(f"Loading {num_examples} examples from WikiText-103...")

        dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        texts = []

        for example in dataset:
            if not example["text"] or len(example["text"].strip()) < 100:
                continue

            texts.append(example["text"])
            if len(texts) >= num_examples:
                break

        logger.info(f"Loaded {len(texts)} text examples")
        return texts

    def _check_pma_merge(self):
        """Check if we should perform ByteDance PMA merging"""
        if not self.config["model_merging"]["enabled"]:
            return False

        for merge_config in self.config["model_merging"]["merge_schedule"]:
            if self.global_step == merge_config["merge_at_step"]:
                weights = merge_config["merge_weights"]
                logger.info(
                    f"🔄 ByteDance PMA merge at step {self.global_step} with weights {weights}"
                )
                if self.mlflow_enabled:
                    try:
                        mlflow.log_metric("pma_merge", 1.0, step=self.global_step)
                    except:
                        pass
                return True
        return False

    def train_stage(self, stage_name: str, stage: TrainingStage):
        """Train a single stage using distributed workers"""
        logger.info(f"🚀 Starting {stage_name}: {stage.name}")
        logger.info(f"  Tokens: {stage.duration_tokens:,}, LR: {stage.learning_rate}")
        logger.info(
            f"  Batch size: {stage.batch_size} per worker × {self.num_workers} workers = {stage.batch_size * self.num_workers} total"
        )
        logger.info(f"  Context: {stage.context_length}")

        start_time = time.time()

        # Calculate training parameters
        tokens_per_batch = stage.batch_size * stage.context_length * self.num_workers
        total_steps = stage.duration_tokens // tokens_per_batch

        logger.info(f"  Total steps: {total_steps}")

        # Load dataset
        num_examples_needed = total_steps * stage.batch_size * self.num_workers * 2  # Extra buffer
        texts = self._load_dataset_texts(stage, num_examples_needed)

        if not texts:
            logger.error(f"No texts loaded for {stage_name}")
            return

        # Training loop
        step = 0
        optimizer_states = [None] * self.num_workers  # Track optimizer state per worker

        for step in range(total_steps):
            # Prepare batch data for each worker
            batch_futures = []
            for worker_idx, worker in enumerate(self.workers):
                # Get different text subset for each worker
                start_idx = (step * self.num_workers + worker_idx) * stage.batch_size
                end_idx = start_idx + stage.batch_size
                worker_texts = (
                    texts[start_idx:end_idx]
                    if start_idx < len(texts)
                    else texts[: stage.batch_size]
                )

                # Prepare batch on each worker
                batch_future = worker.prepare_data_batch.remote(stage, worker_texts)
                batch_futures.append(batch_future)

            # Get prepared batches
            batches = ray.get(batch_futures)

            # Perform training step on each worker
            train_futures = []
            for worker_idx, (worker, batch) in enumerate(zip(self.workers, batches)):
                train_future = worker.train_step.remote(
                    batch, optimizer_states[worker_idx], stage.learning_rate
                )
                train_futures.append(train_future)

            # Get training results
            train_results = ray.get(train_futures)

            # Update optimizer states
            for worker_idx, result in enumerate(train_results):
                optimizer_states[worker_idx] = result["optimizer_state"]

            # Aggregate results
            avg_loss = sum(result["loss"] for result in train_results) / len(train_results)
            total_gpu_memory = sum(result["gpu_memory"] for result in train_results)

            self.global_step += 1

            # Model averaging (simplified ByteDance PMA)
            if self._check_pma_merge():
                logger.info("Performing model averaging across workers...")
                # Get all model states
                model_states = ray.get([worker.get_model_state.remote() for worker in self.workers])

                # Average model parameters (simplified)
                avg_state = {}
                for key in model_states[0].keys():
                    avg_state[key] = torch.stack([state[key] for state in model_states]).mean(dim=0)

                # Set averaged state to all workers
                ray.get([worker.set_model_state.remote(avg_state) for worker in self.workers])
                logger.info("Model averaging completed")

            # Logging
            if step % 5 == 0 or step == 0:
                perplexity = np.exp(min(avg_loss, 10))
                elapsed = time.time() - start_time
                tokens_per_sec = (step + 1) * tokens_per_batch / elapsed

                logger.info(
                    f"  Step {step+1}/{total_steps} | Loss: {avg_loss:.4f} | PPL: {perplexity:.2f} | {tokens_per_sec:.0f} tok/s | GPU: {total_gpu_memory:.1f}GB"
                )

                if self.mlflow_enabled:
                    try:
                        mlflow.log_metrics(
                            {
                                f"{stage_name}_loss": avg_loss,
                                f"{stage_name}_perplexity": perplexity,
                                "tokens_per_second": tokens_per_sec,
                                "global_step": self.global_step,
                                "workers_used": self.num_workers,
                                "total_gpu_memory_gb": total_gpu_memory,
                            },
                            step=self.global_step,
                        )
                    except Exception as e:
                        if step == 0:
                            logger.warning(f"MLflow logging failed: {e}")

        elapsed = time.time() - start_time
        tokens_processed = total_steps * tokens_per_batch
        logger.info(f"✅ Completed {stage_name} in {elapsed/60:.1f} minutes")
        logger.info(
            f"📊 Processed {tokens_processed:,} tokens at {tokens_processed/elapsed:.0f} tok/s"
        )

    def train(self):
        """Run full multi-stage distributed training"""
        run_name = f"bytedance-ray-distributed-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

        if self.mlflow_enabled:
            try:
                with mlflow.start_run(run_name=run_name):
                    self._run_training()
            except Exception as e:
                logger.error(f"MLflow run failed: {e}")
                self._run_training()
        else:
            self._run_training()

    def _run_training(self):
        # Log parameters
        if self.mlflow_enabled:
            try:
                mlflow.log_params(
                    {
                        "num_stages": len(self.stages),
                        "config_source": "embedded",
                        "training_type": "ray_distributed",
                        "num_workers": self.num_workers,
                        "cache_enabled": "fast",
                    }
                )
            except:
                pass

        logger.info("=" * 80)
        logger.info("🎯 ByteDance PMA Training - Ray Distributed Version")
        logger.info("=" * 80)

        cluster_resources = ray.cluster_resources()
        logger.info(
            f"🔥 Ray cluster: {int(cluster_resources.get('GPU', 0))} GPUs, {int(cluster_resources.get('CPU', 0))} CPUs"
        )
        logger.info(f"⚡ Distributed workers: {self.num_workers}")
        logger.info(f"🌊 Training stages: {len(self.stages)}")
        logger.info(f"🚀 Cache: /fast directory")

        total_tokens = sum(s.duration_tokens for s in self.stages.values())
        logger.info(f"📝 Total tokens: {total_tokens:,}")
        logger.info("=" * 80)

        # Train all stages
        overall_start = time.time()
        for stage_idx, (stage_name, stage) in enumerate(self.stages.items()):
            logger.info(f"\n📍 Stage {stage_idx + 1}/{len(self.stages)}")
            self.train_stage(stage_name, stage)

        overall_elapsed = time.time() - overall_start

        logger.info("=" * 80)
        logger.info("✅ All stages completed!")
        logger.info(f"🕐 Total time: {overall_elapsed/60:.1f} minutes")
        logger.info(f"📊 Overall speed: {total_tokens/overall_elapsed:.0f} tok/s")
        logger.info(f"⚡ Distributed acceleration: {self.num_workers}x workers")
        logger.info("=" * 80)

        if self.mlflow_enabled:
            try:
                mlflow.log_metric("training_completed", 1.0)
                mlflow.log_metric("total_time_minutes", overall_elapsed / 60)
                mlflow.log_metric("overall_tokens_per_second", total_tokens / overall_elapsed)
            except:
                pass


def main():
    logger.info("🚀 Initializing Ray Distributed ByteDance PMA training...")
    trainer = RayDistributedTrainer()
    trainer.train()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
