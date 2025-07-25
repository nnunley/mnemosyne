#!/usr/bin/env python3
"""
Hybrid Titans Training System

Combines:
1. ByteDance PMA (temporal checkpoint averaging) - PRIMARY
2. Distributed scatter-gather (parallel worker averaging) - OPTIONAL
3. Titans memory system
4. MLflow tracking
"""

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import our components
from bytedance_pma_correct import PMAConfig, PMAHandler
from transformers import GPT2Tokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TitansConfig:
    """Configuration for Titans model with PMA"""

    # Model architecture
    vocab_size: int = 50257
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    sequence_length: int = 512

    # Memory bank
    memory_size: int = 10000
    surprise_threshold: float = 0.5

    # Training
    batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000

    # Total training
    total_tokens: int = int(50e9)  # 50B tokens
    total_steps: Optional[int] = None

    # PMA configuration
    pma_enabled: bool = True
    pma_start_fraction: float = 0.3
    pma_merge_fraction: float = 0.8
    pma_method: str = "sma"  # sma, wma, ema

    # Distributed options
    distributed_mode: bool = False
    num_workers: int = 2

    def __post_init__(self):
        if self.total_steps is None:
            tokens_per_step = self.batch_size * self.sequence_length
            self.total_steps = self.total_tokens // tokens_per_step


class TitansMemoryModel(nn.Module):
    """Enhanced Titans model with surprise-based memory"""

    def __init__(self, config: TitansConfig):
        super().__init__()
        self.config = config

        # Embeddings
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.sequence_length, config.hidden_size)

        # Memory bank with importance scoring
        self.memory_bank = nn.Parameter(torch.randn(config.memory_size, config.hidden_size) * 0.02)
        self.importance_scores = nn.Parameter(torch.zeros(config.memory_size))
        self.access_counts = nn.Parameter(torch.zeros(config.memory_size))

        # Transformer layers
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=config.hidden_size,
                    nhead=config.num_heads,
                    dim_feedforward=config.hidden_size * 4,
                    batch_first=True,
                    activation="gelu",
                )
                for _ in range(config.num_layers)
            ]
        )

        # Output
        self.ln_f = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights following GPT-style initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def compute_surprise(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute surprise scores for memory storage"""
        batch_size, seq_len, hidden_size = hidden_states.shape
        hidden_flat = hidden_states.view(-1, hidden_size)

        # Compute similarities with memory bank
        similarities = torch.mm(hidden_flat, self.memory_bank.t())
        max_similarities, _ = similarities.max(dim=1)

        # Surprise = 1 - max_similarity (normalized)
        surprise_scores = 1.0 - torch.sigmoid(max_similarities)
        return surprise_scores.view(batch_size, seq_len)

    def store_memories(self, hidden_states: torch.Tensor, surprise_scores: torch.Tensor):
        """Store high-surprise states in memory bank"""
        batch_size, seq_len, hidden_size = hidden_states.shape
        high_surprise_mask = surprise_scores > self.config.surprise_threshold

        if high_surprise_mask.any():
            high_surprise_states = hidden_states[high_surprise_mask]

            # Find least important memory slots
            _, least_important_indices = self.importance_scores.topk(
                min(len(high_surprise_states), self.config.memory_size), largest=False
            )

            num_updates = min(len(high_surprise_states), len(least_important_indices))
            if num_updates > 0:
                # Update memory bank
                self.memory_bank.data[least_important_indices[:num_updates]] = high_surprise_states[
                    :num_updates
                ].detach()

                # Update importance scores
                new_importance = surprise_scores[high_surprise_mask][:num_updates].detach()
                self.importance_scores.data[least_important_indices[:num_updates]] = new_importance

                # Update access counts
                self.access_counts.data[least_important_indices[:num_updates]] += 1.0

    def retrieve_memories(self, query: torch.Tensor, top_k: int = 16) -> torch.Tensor:
        """Retrieve relevant memories"""
        batch_size, seq_len, hidden_size = query.shape
        query_flat = query.view(-1, hidden_size)

        # Compute similarities
        similarities = torch.mm(query_flat, self.memory_bank.t())
        top_values, top_indices = similarities.topk(top_k, dim=1)

        # Get retrieved memories
        retrieved = self.memory_bank[top_indices]

        # Update access counts
        unique_indices = torch.unique(top_indices.flatten())
        self.access_counts.data[unique_indices] += 1.0

        # Apply attention weights
        attention_weights = F.softmax(top_values, dim=-1)
        weighted_memories = (attention_weights.unsqueeze(-1) * retrieved).sum(dim=1)

        return weighted_memories.view(batch_size, seq_len, hidden_size)

    def forward(
        self, input_ids: torch.Tensor, store_memories: bool = True
    ) -> Tuple[torch.Tensor, Dict]:
        """Forward pass with memory operations"""
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Embeddings
        token_embeds = self.token_embedding(input_ids)
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        position_embeds = self.position_embedding(position_ids)

        x = token_embeds + position_embeds

        # Compute surprise and store memories
        surprise_scores = self.compute_surprise(x)
        if store_memories:
            self.store_memories(x, surprise_scores)

        # Retrieve and integrate memories
        retrieved_memories = self.retrieve_memories(x)
        x = x + 0.1 * retrieved_memories

        # Transformer layers
        for layer in self.layers:
            x = layer(x)

        # Output
        x = self.ln_f(x)
        logits = self.lm_head(x)

        # Compute memory statistics
        memory_stats = {
            "surprise_score": surprise_scores.mean().item(),
            "memory_utilization": (self.access_counts > 0).float().mean().item(),
            "avg_importance": self.importance_scores.mean().item(),
        }

        return logits, memory_stats


class HybridTitansTrainer:
    """Hybrid trainer with ByteDance PMA and optional distributed training"""

    def __init__(self, config: TitansConfig, device: str = "cuda:0"):
        self.config = config
        self.device = torch.device(device)

        # Model and optimizer
        self.model = TitansMemoryModel(config).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )

        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=config.learning_rate,
            total_steps=config.total_steps,
            pct_start=0.1,
        )

        # Mixed precision
        self.scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

        # Tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # PMA handler
        if config.pma_enabled:
            model_size = sum(p.numel() for p in self.model.parameters())
            pma_config = PMAConfig(
                model_size=model_size,
                total_tokens=config.total_tokens,
                num_checkpoints_to_merge=10,
                averaging_method=config.pma_method,
                start_fraction=config.pma_start_fraction,
                merge_fraction=config.pma_merge_fraction,
            )
            self.pma_handler = PMAHandler(pma_config)
            logger.info(f"PMA enabled: {pma_config}")
        else:
            self.pma_handler = None

        # Distributed coordinator (optional)
        self.distributed_coordinator = None
        if config.distributed_mode:
            # Import and setup distributed coordinator
            from advanced_pwa_coordinator import AdvancedPWACoordinator

            self.distributed_coordinator = AdvancedPWACoordinator(
                pwa_method="combined", pwa_interval=50
            )

        # Training state
        self.global_step = 0
        self.epoch = 0

        # Log model info
        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Titans model: {total_params:,} parameters")
        logger.info(
            f"Training for {config.total_steps:,} steps ({config.total_tokens/1e9:.1f}B tokens)"
        )

    def generate_training_data(self, batch_size: int) -> torch.Tensor:
        """Generate synthetic training data"""
        # Enhanced synthetic data generation
        vocab_size = self.config.vocab_size
        seq_len = self.config.sequence_length

        # Create more realistic token distributions
        input_ids = torch.randint(
            low=1000,  # Skip very low token IDs
            high=vocab_size - 1000,  # Skip very high token IDs
            size=(batch_size, seq_len),
            device=self.device,
        )

        return input_ids

    def train_step(self, batch: torch.Tensor) -> Dict:
        """Single training step"""
        self.model.train()

        input_ids = batch
        targets = torch.cat([input_ids[:, 1:], input_ids[:, :1]], dim=1)

        self.optimizer.zero_grad()

        # Forward pass with mixed precision
        if self.scaler:
            with torch.cuda.amp.autocast():
                logits, memory_stats = self.model(input_ids, store_memories=True)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            logits, memory_stats = self.model(input_ids, store_memories=True)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

        self.scheduler.step()

        # Combine metrics
        metrics = {
            "loss": loss.item(),
            "perplexity": torch.exp(loss).item(),
            "learning_rate": self.scheduler.get_last_lr()[0],
            **memory_stats,
        }

        return metrics

    def evaluate(self, num_batches: int = 10) -> Dict:
        """Evaluate model"""
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for _ in range(num_batches):
                batch = self.generate_training_data(self.config.batch_size)
                input_ids = batch
                targets = torch.cat([input_ids[:, 1:], input_ids[:, :1]], dim=1)

                logits, _ = self.model(input_ids, store_memories=False)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
                total_loss += loss.item()

        avg_loss = total_loss / num_batches
        return {"eval_loss": avg_loss, "eval_perplexity": np.exp(avg_loss)}

    def train(self):
        """Main training loop with PMA integration"""
        logger.info("🚀 Starting Hybrid Titans Training")

        # Setup MLflow
        mlflow.set_tracking_uri("http://<gpu-host>:30500")
        mlflow.set_experiment("hybrid-titans-pma")

        # Log configuration
        mlflow.log_params(
            {
                "model_size": sum(p.numel() for p in self.model.parameters()),
                "total_steps": self.config.total_steps,
                "total_tokens": self.config.total_tokens,
                "batch_size": self.config.batch_size,
                "learning_rate": self.config.learning_rate,
                "memory_size": self.config.memory_size,
                "pma_enabled": self.config.pma_enabled,
                "pma_method": self.config.pma_method,
                "distributed_mode": self.config.distributed_mode,
            }
        )

        start_time = time.time()

        for step in range(1, self.config.total_steps + 1):
            self.global_step = step

            # Generate batch
            batch = self.generate_training_data(self.config.batch_size)

            # Training step
            metrics = self.train_step(batch)

            # PMA checkpoint handling
            if self.pma_handler:
                # Check if we should save checkpoint for PMA
                if self.pma_handler.should_save_checkpoint(step, self.config.total_steps):
                    self.pma_handler.save_checkpoint(self.model, self.optimizer, step, metrics)

                # Check if we should perform PMA merge
                if self.pma_handler.should_perform_merge(step, self.config.total_steps):
                    logger.info("🎯 Performing ByteDance PMA merge")

                    # Get averaged model
                    original_model = self.model
                    averaged_model = self.pma_handler.perform_merge(self.model)

                    # Evaluate both models
                    original_eval = self.evaluate()

                    # Switch to averaged model
                    self.model = averaged_model.to(self.device)
                    averaged_eval = self.evaluate()

                    # Log comparison
                    mlflow.log_metrics(
                        {
                            "pma_original_loss": original_eval["eval_loss"],
                            "pma_averaged_loss": averaged_eval["eval_loss"],
                            "pma_improvement": original_eval["eval_loss"]
                            - averaged_eval["eval_loss"],
                            "pma_merge_step": step,
                        },
                        step=step,
                    )

                    logger.info(
                        f"PMA Results: Original loss: {original_eval['eval_loss']:.4f}, "
                        f"Averaged loss: {averaged_eval['eval_loss']:.4f}"
                    )

                    # Continue training with averaged model
                    # Recreate optimizer for new model
                    self.optimizer = torch.optim.AdamW(
                        self.model.parameters(),
                        lr=self.config.learning_rate,
                        weight_decay=self.config.weight_decay,
                    )

                    # Reset scheduler
                    remaining_steps = self.config.total_steps - step
                    self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                        self.optimizer,
                        max_lr=self.config.learning_rate,
                        total_steps=remaining_steps,
                        pct_start=0.1,
                    )

            # Distributed coordination (if enabled)
            if self.distributed_coordinator and step % 100 == 0:
                # This would integrate with our scatter-gather system
                pass

            # Logging
            if step % 100 == 0:
                # Regular evaluation
                eval_metrics = self.evaluate()

                # Combine all metrics
                all_metrics = {**metrics, **eval_metrics}
                mlflow.log_metrics(all_metrics, step=step)

                # Progress logging
                elapsed = time.time() - start_time
                steps_per_sec = step / elapsed
                eta = (self.config.total_steps - step) / steps_per_sec if steps_per_sec > 0 else 0

                logger.info(
                    f"Step {step}/{self.config.total_steps} "
                    f"| Loss: {metrics['loss']:.4f} "
                    f"| PPL: {metrics['perplexity']:.2f} "
                    f"| Memory: {metrics['memory_utilization']:.2%} "
                    f"| ETA: {eta/3600:.1f}h"
                )

        logger.info("🎉 Training completed!")

        # Final model save
        final_checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
            "final_step": self.global_step,
        }

        torch.save(final_checkpoint, "final_titans_model.pt")
        logger.info("Saved final model to final_titans_model.pt")


def main():
    """Main training script"""
    # Configuration
    config = TitansConfig(
        # Model
        hidden_size=768,
        num_layers=12,
        memory_size=10000,
        # Training
        batch_size=8,
        learning_rate=1e-4,
        total_tokens=int(10e9),  # 10B tokens for demo
        # PMA
        pma_enabled=True,
        pma_method="sma",
        pma_start_fraction=0.3,
        pma_merge_fraction=0.8,
        # Distributed (optional)
        distributed_mode=False,
    )

    # Create trainer
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    trainer = HybridTitansTrainer(config, device)

    # Train
    trainer.train()


if __name__ == "__main__":
    main()
