#!/usr/bin/env python3
"""
Titans Memory System - Working GPU Version
"""
import logging
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Tokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TitansMemoryConfig:
    memory_size: int = 10000
    sequence_length: int = 384
    batch_size: int = 6
    hidden_size: int = 768
    num_layers: int = 6
    num_heads: int = 12
    vocab_size: int = 50257
    surprise_threshold: float = 0.5
    mlflow_experiment: str = "roadmap-phase3-titans-gpu-working"
    learning_rate: float = 1e-4
    num_epochs: int = 3


class SurpriseMemoryBank(nn.Module):
    def __init__(self, config: TitansMemoryConfig):
        super().__init__()
        self.config = config
        self.memory_bank = nn.Parameter(torch.randn(config.memory_size, config.hidden_size) * 0.02)
        self.importance_scores = nn.Parameter(torch.zeros(config.memory_size))
        self.access_counts = nn.Parameter(torch.zeros(config.memory_size))

    def compute_surprise(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_size = hidden_states.shape
        hidden_flat = hidden_states.view(-1, hidden_size)
        similarities = torch.mm(hidden_flat, self.memory_bank.t())
        max_similarities, _ = similarities.max(dim=1)
        surprise_scores = 1.0 - torch.sigmoid(max_similarities)
        return surprise_scores.view(batch_size, seq_len)

    def store_memories(self, hidden_states: torch.Tensor, surprise_scores: torch.Tensor):
        batch_size, seq_len, hidden_size = hidden_states.shape
        high_surprise_mask = surprise_scores > self.config.surprise_threshold

        if high_surprise_mask.any():
            high_surprise_states = hidden_states[high_surprise_mask]
            _, least_important_indices = self.importance_scores.topk(
                min(len(high_surprise_states), self.config.memory_size), largest=False
            )

            num_updates = min(len(high_surprise_states), len(least_important_indices))
            if num_updates > 0:
                self.memory_bank.data[least_important_indices[:num_updates]] = high_surprise_states[
                    :num_updates
                ].detach()
                new_importance = surprise_scores[high_surprise_mask][:num_updates].detach()
                self.importance_scores.data[least_important_indices[:num_updates]] = new_importance
                self.access_counts.data[least_important_indices[:num_updates]] += 1.0

    def retrieve_memories(self, query: torch.Tensor, top_k: int = 16) -> torch.Tensor:
        batch_size, seq_len, hidden_size = query.shape
        query_flat = query.view(-1, hidden_size)
        similarities = torch.mm(query_flat, self.memory_bank.t())
        _, top_indices = similarities.topk(top_k, dim=1)
        retrieved = self.memory_bank[top_indices]
        unique_indices = torch.unique(top_indices.flatten())
        self.access_counts.data[unique_indices] += 1.0
        return retrieved.view(batch_size, seq_len, top_k, hidden_size)


class TitansAttention(nn.Module):
    def __init__(self, config: TitansMemoryConfig):
        super().__init__()
        self.config = config
        self.attention = nn.MultiheadAttention(
            embed_dim=config.hidden_size, num_heads=config.num_heads, dropout=0.1, batch_first=True
        )
        self.memory_attention = nn.MultiheadAttention(
            embed_dim=config.hidden_size, num_heads=config.num_heads, dropout=0.1, batch_first=True
        )

    def forward(self, x: torch.Tensor, memory: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_out, _ = self.attention(x, x, x)
        if memory is not None:
            batch_size, seq_len, top_k, hidden_size = memory.shape
            memory_flat = memory.view(batch_size, seq_len * top_k, hidden_size)
            mem_attn_out, _ = self.memory_attention(x, memory_flat, memory_flat)
            return attn_out + 0.1 * mem_attn_out
        return attn_out


class TitansTransformerBlock(nn.Module):
    def __init__(self, config: TitansMemoryConfig):
        super().__init__()
        self.attention = TitansAttention(config)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.hidden_size, 4 * config.hidden_size),
            nn.GELU(),
            nn.Linear(4 * config.hidden_size, config.hidden_size),
            nn.Dropout(0.1),
        )
        self.layer_norm1 = nn.LayerNorm(config.hidden_size)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size)

    def forward(self, x: torch.Tensor, memory: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_out = self.attention(self.layer_norm1(x), memory)
        x = x + attn_out
        ff_out = self.feed_forward(self.layer_norm2(x))
        x = x + ff_out
        return x


class TitansMemoryModel(nn.Module):
    def __init__(self, config: TitansMemoryConfig):
        super().__init__()
        self.config = config
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = nn.Embedding(config.sequence_length, config.hidden_size)
        self.memory_bank = SurpriseMemoryBank(config)
        self.layers = nn.ModuleList(
            [TitansTransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.ln_f = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(
        self, input_ids: torch.Tensor, store_memories: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        token_embeddings = self.embeddings(input_ids)
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        position_embeddings = self.position_embeddings(position_ids)
        x = token_embeddings + position_embeddings

        surprise_scores = self.memory_bank.compute_surprise(x)
        if store_memories:
            self.memory_bank.store_memories(x, surprise_scores)

        retrieved_memories = self.memory_bank.retrieve_memories(x)

        for layer in self.layers:
            x = layer(x, retrieved_memories)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits, surprise_scores


class TitansMemoryTrainer:
    def __init__(self, config: TitansMemoryConfig):
        self.config = config

        # Force GPU usage and fail if not available
        if not torch.cuda.is_available():
            raise RuntimeError("❌ CUDA not available! This job requires GPU execution.")

        # Select the largest GPU available
        gpu_count = torch.cuda.device_count()
        if gpu_count >= 2:
            gpu_memories = []
            for i in range(gpu_count):
                props = torch.cuda.get_device_properties(i)
                gpu_memories.append((i, props.total_memory, props.name))
                logger.info(f"   GPU {i}: {props.name} ({props.total_memory / 1e9:.1f}GB)")

            gpu_memories.sort(key=lambda x: x[1], reverse=True)
            selected_gpu = gpu_memories[0][0]
            self.device = torch.device(f"cuda:{selected_gpu}")
            logger.info(
                f"✅ Selected GPU {selected_gpu}: {gpu_memories[0][2]} ({gpu_memories[0][1] / 1e9:.1f}GB)"
            )
        else:
            self.device = torch.device("cuda:0")
            props = torch.cuda.get_device_properties(0)
            logger.info(f"✅ Using single GPU: {props.name} ({props.total_memory / 1e9:.1f}GB)")

        torch.cuda.set_device(self.device)
        self.model = TitansMemoryModel(config).to(self.device)

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(
            f"📊 Model size: {total_params:,} total parameters ({trainable_params:,} trainable)"
        )
        logger.info(
            f"📊 Estimated size: {total_params * 4 / 1e9:.2f}GB (fp32) / {total_params * 2 / 1e9:.2f}GB (fp16)"
        )

        self.use_amp = True
        self.scaler = torch.cuda.amp.GradScaler()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.learning_rate, weight_decay=0.01, betas=(0.9, 0.95)
        )

        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.setup_mlflow()

    def setup_mlflow(self):
        try:
            mlflow.set_tracking_uri("http://<gpu-host>:30500")
            mlflow.set_experiment(self.config.mlflow_experiment)

            mlflow.log_param("model_size", f"{sum(p.numel() for p in self.model.parameters()):,}")
            mlflow.log_param("gpu_device", str(self.device))
            mlflow.log_param("mixed_precision", self.use_amp)
            mlflow.log_param("optimizer", "AdamW")
            mlflow.log_param("memory_size", self.config.memory_size)
            mlflow.log_param("sequence_length", self.config.sequence_length)
            mlflow.log_param("batch_size", self.config.batch_size)
            mlflow.log_param("hidden_size", self.config.hidden_size)
            mlflow.log_param("num_layers", self.config.num_layers)

            props = torch.cuda.get_device_properties(self.device)
            mlflow.log_param("gpu_name", props.name)
            mlflow.log_param("gpu_memory_gb", f"{props.total_memory / 1e9:.1f}")

            logger.info("✅ MLflow tracking configured")
        except Exception as e:
            logger.warning(f"⚠️ MLflow setup failed: {e}")

    def compute_loss(
        self, logits: torch.Tensor, targets: torch.Tensor, surprise_scores: torch.Tensor
    ) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            logits.contiguous().view(-1, logits.size(-1)),
            targets.contiguous().view(-1),
            reduction="none",
        )
        ce_loss = ce_loss.view(targets.shape)
        surprise_weights = 1.0 + surprise_scores.detach()
        weighted_loss = ce_loss * surprise_weights
        return weighted_loss.mean()

    def generate_synthetic_data(self, num_samples: int = 100) -> List[str]:
        texts = [
            "The quick brown fox jumps over the lazy dog and runs through the dense forest with incredible speed.",
            "Machine learning models require large amounts of high-quality data to train effectively and generalize well to new tasks.",
            "Attention mechanisms allow neural networks to focus on relevant parts of the input sequence dynamically during processing.",
            "Deep neural networks can learn complex hierarchical patterns from high-dimensional data representations efficiently.",
            "Large language models demonstrate emergent capabilities and reasoning abilities when scaled to massive parameter counts.",
            "Transformers use self-attention mechanisms to process input sequences in parallel for improved computational efficiency.",
            "Transfer learning leverages pretrained models to quickly adapt to new tasks with limited training data available.",
            "Gradient descent optimization iteratively updates model parameters to minimize the training loss function over time.",
            "Regularization techniques like dropout and weight decay prevent overfitting on training datasets effectively.",
            "Memory-augmented neural networks can store and retrieve information for long-term reasoning tasks successfully.",
        ]

        synthetic_data = []
        for i in range(num_samples):
            base_text = texts[i % len(texts)]
            prefixes = [
                "Example",
                "Case study",
                "Research shows",
                "Studies indicate",
                "Analysis reveals",
            ]
            suffixes = [
                "This demonstrates advanced sequence modeling capabilities in modern architectures.",
                "These patterns emerge through gradient-based optimization and backpropagation learning algorithms.",
                "Such behaviors indicate sophisticated internal representations and feature learning mechanisms.",
                "This phenomenon highlights the importance of architectural design choices in deep learning systems.",
                "These observations suggest that scale and complexity enable emergent intelligence in language models.",
            ]

            prefix = prefixes[i % len(prefixes)]
            suffix = suffixes[i % len(suffixes)]
            extended_text = f"{prefix} {i+1}: {base_text} {suffix}"
            synthetic_data.append(extended_text)

        return synthetic_data

    def train_epoch(self, data: List[str]) -> Dict[str, float]:
        self.model.train()
        total_loss = 0
        total_surprise = 0
        num_batches = 0

        for i in range(0, len(data), self.config.batch_size):
            batch_texts = data[i : i + self.config.batch_size]

            encoded = self.tokenizer(
                batch_texts,
                max_length=self.config.sequence_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )

            input_ids = encoded["input_ids"].to(self.device)
            targets = torch.cat([input_ids[:, 1:], input_ids[:, :1]], dim=1)

            self.optimizer.zero_grad()

            if self.use_amp:
                with torch.cuda.amp.autocast():
                    logits, surprise_scores = self.model(input_ids, store_memories=True)
                    loss = self.compute_loss(logits, targets, surprise_scores)

                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits, surprise_scores = self.model(input_ids, store_memories=True)
                loss = self.compute_loss(logits, targets, surprise_scores)
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()
            total_surprise += surprise_scores.mean().item()
            num_batches += 1

            if num_batches % 3 == 0:
                avg_loss = total_loss / num_batches
                avg_surprise = total_surprise / num_batches
                logger.info(
                    f"  Batch {num_batches}: loss={avg_loss:.4f}, surprise={avg_surprise:.4f}"
                )

                allocated = torch.cuda.memory_allocated(self.device) / 1e9
                cached = torch.cuda.memory_reserved(self.device) / 1e9
                logger.info(f"    GPU Memory: {allocated:.1f}GB allocated, {cached:.1f}GB cached")

        return {
            "train_loss": total_loss / num_batches,
            "train_surprise": total_surprise / num_batches,
        }

    def train(self):
        logger.info("🚀 Starting Titans Memory training with GPU acceleration...")

        train_data = self.generate_synthetic_data(90)
        logger.info(f"📚 Generated {len(train_data)} training samples")

        for epoch in range(self.config.num_epochs):
            start_time = time.time()
            logger.info(f"\n🔄 Epoch {epoch + 1}/{self.config.num_epochs}")

            metrics = self.train_epoch(train_data)
            perplexity = math.exp(min(metrics["train_loss"], 10))
            epoch_time = time.time() - start_time

            logger.info(f"✅ Epoch {epoch + 1} completed in {epoch_time:.1f}s")
            logger.info(f"   Loss: {metrics['train_loss']:.4f}")
            logger.info(f"   Perplexity: {perplexity:.2f}")
            logger.info(f"   Surprise: {metrics['train_surprise']:.4f}")

            try:
                mlflow.log_metrics(
                    {
                        "epoch": epoch + 1,
                        "train_loss": metrics["train_loss"],
                        "perplexity": perplexity,
                        "surprise_score": metrics["train_surprise"],
                        "epoch_time": epoch_time,
                    },
                    step=epoch,
                )
            except Exception as e:
                logger.warning(f"⚠️ MLflow logging failed: {e}")

        logger.info("🎉 Training completed successfully!")

        memory_usage = self.model.memory_bank.access_counts.sum().item()
        active_memories = (self.model.memory_bank.access_counts > 0).sum().item()

        logger.info(f"📊 Final memory usage: {memory_usage:.0f} total accesses")
        logger.info(f"📊 Active memories: {active_memories} / {self.config.memory_size}")
        logger.info(f"📊 Memory utilization: {active_memories / self.config.memory_size:.2%}")


def main():
    logger.info("🚀 Initializing Titans Memory System with GPU-First Execution...")

    config = TitansMemoryConfig(
        memory_size=10000,
        sequence_length=384,
        batch_size=6,
        hidden_size=768,
        num_layers=6,
        num_heads=12,
        mlflow_experiment="roadmap-phase3-titans-gpu-working",
    )

    trainer = TitansMemoryTrainer(config)
    trainer.train()

    logger.info("✅ Titans Memory training completed!")


if __name__ == "__main__":
    main()
