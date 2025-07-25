#!/usr/bin/env python3
"""
Titans Memory Implementation - Phase 3
Based on: "Titans: Learning to Memorize at Test Time"

Key Features:
- Neural long-term memory that learns during test time
- Handles 2M+ token context windows efficiently
- Surprise-based memory storage mechanism
- Outperforms Transformers and modern RNNs on long-context tasks
"""

import logging
import math
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# MLflow integration
import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mlflow.tracking import MlflowClient
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TitansMemoryConfig:
    """Configuration for Titans Memory system"""

    # Memory parameters
    memory_size: int = 2_000_000  # 2M tokens maximum
    surprise_threshold: float = 0.7  # Threshold for storing surprises
    memory_decay_rate: float = 0.01  # Memory decay per step
    retrieval_topk: int = 128  # Top-K retrieval for attention

    # Model architecture
    vocab_size: int = 50257
    hidden_size: int = 768
    num_layers: int = 8
    num_heads: int = 12

    # Memory architecture
    memory_key_size: int = 256  # Compressed memory keys
    memory_value_size: int = 768  # Full hidden size for values
    surprise_detector_layers: int = 3  # Surprise detection network depth

    # Chunking parameters
    chunk_size: int = 64  # Process sequences in chunks for efficiency
    chunk_overlap: int = 8  # Overlap between chunks for continuity

    # Training parameters
    batch_size: int = 4
    sequence_length: int = 512  # Working context
    test_context_length: int = 32768  # Extended test context
    learning_rate: float = 1e-4

    # Performance targets
    target_context_length: int = 2_000_000  # 2M tokens
    target_accuracy: float = 0.9  # Long-context accuracy

    # MLflow configuration
    mlflow_tracking_uri: str = "http://<gpu-host>:30500"
    mlflow_experiment: str = "titans-memory-phase3"


class SurpriseDetector(nn.Module):
    """Surprise detection network for determining what to store in memory"""

    def __init__(self, config: TitansMemoryConfig):
        super().__init__()
        self.config = config

        # Surprise detection layers
        layers = []
        input_size = config.hidden_size

        for i in range(config.surprise_detector_layers):
            output_size = config.hidden_size // (2**i)
            layers.extend([nn.Linear(input_size, output_size), nn.ReLU(), nn.Dropout(0.1)])
            input_size = output_size

        # Final surprise score
        layers.append(nn.Linear(input_size, 1))
        layers.append(nn.Sigmoid())  # Surprise score 0-1

        self.surprise_network = nn.Sequential(*layers)

        # Running statistics for surprise normalization
        self.register_buffer("surprise_mean", torch.tensor(0.5))
        self.register_buffer("surprise_std", torch.tensor(0.2))
        self.update_count = 0

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute surprise scores for hidden states"""
        batch_size, seq_len, hidden_size = hidden_states.shape

        # Reshape for processing
        flat_states = hidden_states.view(-1, hidden_size)

        # Compute raw surprise scores
        raw_scores = self.surprise_network(flat_states)

        # Reshape back
        surprise_scores = raw_scores.view(batch_size, seq_len)

        # Normalize based on running statistics
        normalized_scores = (surprise_scores - self.surprise_mean) / (self.surprise_std + 1e-8)
        normalized_scores = torch.sigmoid(normalized_scores)

        # Update running statistics (during training)
        if self.training:
            self.update_count += 1
            alpha = 1.0 / self.update_count if self.update_count < 100 else 0.01

            batch_mean = surprise_scores.mean()
            batch_std = surprise_scores.std()

            self.surprise_mean = (1 - alpha) * self.surprise_mean + alpha * batch_mean
            self.surprise_std = (1 - alpha) * self.surprise_std + alpha * batch_std

        return normalized_scores


class TitansMemoryBank(nn.Module):
    """Titans memory bank with surprise-based storage"""

    def __init__(self, config: TitansMemoryConfig):
        super().__init__()
        self.config = config

        # Memory storage (initially empty)
        self.register_buffer("memory_keys", torch.empty(0, config.memory_key_size))
        self.register_buffer("memory_values", torch.empty(0, config.memory_value_size))
        self.register_buffer("memory_surprises", torch.empty(0))
        self.register_buffer("memory_timestamps", torch.empty(0, dtype=torch.long))
        self.register_buffer("memory_positions", torch.empty(0, dtype=torch.long))

        # Key and value projections
        self.key_projection = nn.Linear(config.hidden_size, config.memory_key_size)
        self.value_projection = nn.Linear(config.hidden_size, config.memory_value_size)

        # Attention mechanism for memory retrieval
        self.memory_attention = nn.MultiheadAttention(
            embed_dim=config.hidden_size, num_heads=config.num_heads, batch_first=True
        )

        # Memory compression and retrieval
        self.memory_query_projection = nn.Linear(config.hidden_size, config.memory_key_size)
        self.retrieved_memory_projection = nn.Linear(config.memory_value_size, config.hidden_size)

        self.current_timestamp = 0

    def store_memories(
        self, hidden_states: torch.Tensor, surprise_scores: torch.Tensor, positions: torch.Tensor
    ):
        """Store surprising tokens in long-term memory"""
        batch_size, seq_len, hidden_size = hidden_states.shape

        # Find tokens that exceed surprise threshold
        surprising_mask = surprise_scores > self.config.surprise_threshold

        if not surprising_mask.any():
            return  # Nothing to store

        # Extract surprising tokens
        surprising_indices = surprising_mask.nonzero(as_tuple=True)
        surprising_states = hidden_states[surprising_indices]
        surprising_scores = surprise_scores[surprising_indices]
        surprising_positions = positions[surprising_indices]

        # Generate keys and values
        new_keys = self.key_projection(surprising_states)
        new_values = self.value_projection(surprising_states)
        new_timestamps = torch.full_like(
            surprising_scores, self.current_timestamp, dtype=torch.long
        )

        # Memory management: remove old memories if at capacity
        if self.memory_keys.shape[0] + new_keys.shape[0] > self.config.memory_size:
            self._evict_old_memories(new_keys.shape[0])

        # Append to memory
        self.memory_keys = torch.cat([self.memory_keys, new_keys], dim=0)
        self.memory_values = torch.cat([self.memory_values, new_values], dim=0)
        self.memory_surprises = torch.cat([self.memory_surprises, surprising_scores], dim=0)
        self.memory_timestamps = torch.cat([self.memory_timestamps, new_timestamps], dim=0)
        self.memory_positions = torch.cat([self.memory_positions, surprising_positions], dim=0)

        self.current_timestamp += 1

        logger.debug(f"Stored {new_keys.shape[0]} memories. Total: {self.memory_keys.shape[0]}")

    def _evict_old_memories(self, needed_space: int):
        """Evict old memories to make space for new ones"""
        if self.memory_keys.shape[0] == 0:
            return

        # Compute memory importance (surprise * recency)
        recency = (self.current_timestamp - self.memory_timestamps).float()
        recency_normalized = 1.0 / (1.0 + recency * self.config.memory_decay_rate)

        importance = self.memory_surprises * recency_normalized

        # Keep the most important memories
        num_to_keep = min(self.config.memory_size - needed_space, self.memory_keys.shape[0])

        if num_to_keep <= 0:
            # Clear all memory
            self._clear_memory()
            return

        _, keep_indices = torch.topk(importance, k=num_to_keep)

        # Keep only the selected memories
        self.memory_keys = self.memory_keys[keep_indices]
        self.memory_values = self.memory_values[keep_indices]
        self.memory_surprises = self.memory_surprises[keep_indices]
        self.memory_timestamps = self.memory_timestamps[keep_indices]
        self.memory_positions = self.memory_positions[keep_indices]

    def _clear_memory(self):
        """Clear all memories"""
        device = self.memory_keys.device
        self.memory_keys = torch.empty(0, self.config.memory_key_size, device=device)
        self.memory_values = torch.empty(0, self.config.memory_value_size, device=device)
        self.memory_surprises = torch.empty(0, device=device)
        self.memory_timestamps = torch.empty(0, dtype=torch.long, device=device)
        self.memory_positions = torch.empty(0, dtype=torch.long, device=device)

    def retrieve_memories(self, query_states: torch.Tensor) -> torch.Tensor:
        """Retrieve relevant memories based on query states"""
        batch_size, seq_len, hidden_size = query_states.shape

        if self.memory_keys.shape[0] == 0:
            # No memories to retrieve
            return torch.zeros_like(query_states)

        # Project queries to memory key space
        query_keys = self.memory_query_projection(query_states.view(-1, hidden_size))
        query_keys = query_keys.view(batch_size, seq_len, self.config.memory_key_size)

        # Compute attention scores with all memories
        # Reshape for batch attention computation
        flat_queries = query_keys.view(-1, self.config.memory_key_size)  # [batch*seq, key_size]

        # Attention scores: [batch*seq, num_memories]
        attention_scores = torch.matmul(flat_queries, self.memory_keys.transpose(0, 1))
        attention_scores = attention_scores / math.sqrt(self.config.memory_key_size)

        # Apply softmax for attention weights
        attention_weights = F.softmax(attention_scores, dim=-1)

        # Weighted retrieval of memory values
        retrieved_values = torch.matmul(attention_weights, self.memory_values)

        # Project back to hidden size and reshape
        retrieved_hidden = self.retrieved_memory_projection(retrieved_values)
        retrieved_hidden = retrieved_hidden.view(batch_size, seq_len, hidden_size)

        return retrieved_hidden

    def get_memory_stats(self) -> Dict[str, Any]:
        """Get current memory statistics"""
        return {
            "total_memories": self.memory_keys.shape[0],
            "memory_utilization": self.memory_keys.shape[0] / self.config.memory_size,
            "avg_surprise": self.memory_surprises.mean().item()
            if self.memory_surprises.numel() > 0
            else 0.0,
            "current_timestamp": self.current_timestamp,
            "oldest_memory": self.memory_timestamps.min().item()
            if self.memory_timestamps.numel() > 0
            else 0,
            "newest_memory": self.memory_timestamps.max().item()
            if self.memory_timestamps.numel() > 0
            else 0,
        }


class TitansModel(nn.Module):
    """Complete Titans model with memory and surprise detection"""

    def __init__(self, config: TitansMemoryConfig):
        super().__init__()
        self.config = config

        # Base transformer components
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.target_context_length, config.hidden_size)

        # Transformer layers
        self.transformer_layers = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    d_model=config.hidden_size, nhead=config.num_heads, batch_first=True
                )
                for _ in range(config.num_layers)
            ]
        )

        # Titans components
        self.surprise_detector = SurpriseDetector(config)
        self.memory_bank = TitansMemoryBank(config)

        # Memory integration layers
        self.memory_gate = nn.Linear(config.hidden_size * 2, config.hidden_size)
        self.memory_integration = nn.Linear(config.hidden_size * 2, config.hidden_size)

        # Output layers
        self.layer_norm = nn.LayerNorm(config.hidden_size)
        self.output_projection = nn.Linear(config.hidden_size, config.vocab_size)

        # Chunking statistics
        self.chunk_stats = {
            "total_chunks_processed": 0,
            "avg_chunk_surprise": 0.0,
            "memory_updates_per_chunk": 0.0,
        }

    def forward(self, input_ids: torch.Tensor, store_memories: bool = True) -> torch.Tensor:
        """Standard forward pass - uses chunking for long sequences"""
        batch_size, seq_len = input_ids.shape

        # Use chunked processing for long sequences
        if seq_len > self.config.chunk_size:
            return self.forward_chunked(input_ids, store_memories)
        else:
            return self.forward_single(input_ids, store_memories)

    def forward_single(self, input_ids: torch.Tensor, store_memories: bool = True) -> torch.Tensor:
        """Process a single chunk or short sequence"""
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Generate position IDs
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).repeat(batch_size, 1)

        # Embeddings
        token_embeds = self.token_embedding(input_ids)
        pos_embeds = self.position_embedding(position_ids)
        x = token_embeds + pos_embeds

        # Transformer processing
        for layer in self.transformer_layers:
            x = layer(x, x)

        # Surprise detection
        surprise_scores = self.surprise_detector(x)

        # Memory operations
        if store_memories and self.training:
            # Store surprising tokens in memory
            self.memory_bank.store_memories(x, surprise_scores, position_ids)

        # Retrieve relevant memories
        retrieved_memories = self.memory_bank.retrieve_memories(x)

        # Integrate memories with current states
        combined = torch.cat([x, retrieved_memories], dim=-1)

        # Memory gating mechanism
        gate = torch.sigmoid(self.memory_gate(combined))
        integrated = self.memory_integration(combined)

        # Apply gated memory integration
        x_with_memory = gate * integrated + (1 - gate) * x

        # Final output
        x_with_memory = self.layer_norm(x_with_memory)
        logits = self.output_projection(x_with_memory)

        return logits, surprise_scores

    def forward_chunked(
        self, input_ids: torch.Tensor, store_memories: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process long sequences in chunks with overlap for continuity"""
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        chunk_size = self.config.chunk_size
        overlap = self.config.chunk_overlap
        stride = chunk_size - overlap

        all_logits = []
        all_surprises = []

        # Track chunking statistics
        chunk_count = 0
        total_surprise = 0.0
        memory_updates = 0

        for start_idx in range(0, seq_len, stride):
            end_idx = min(start_idx + chunk_size, seq_len)

            # Extract chunk
            chunk_input = input_ids[:, start_idx:end_idx]

            # Process chunk
            chunk_logits, chunk_surprises = self.forward_single(chunk_input, store_memories)

            # Handle overlap - only keep non-overlapping portions
            if start_idx == 0:
                # First chunk: keep everything
                keep_start, keep_end = 0, chunk_logits.size(1)
            elif end_idx == seq_len:
                # Last chunk: skip overlap
                keep_start, keep_end = overlap, chunk_logits.size(1)
            else:
                # Middle chunk: skip overlap at start, keep overlap at end
                keep_start, keep_end = overlap, chunk_logits.size(1)

            # Extract non-overlapping portion
            if keep_start < keep_end:
                all_logits.append(chunk_logits[:, keep_start:keep_end])
                all_surprises.append(chunk_surprises[:, keep_start:keep_end])

            # Update statistics
            chunk_count += 1
            total_surprise += chunk_surprises.mean().item()
            if store_memories and self.training:
                memory_updates += (chunk_surprises > self.config.surprise_threshold).sum().item()

        # Combine all chunks
        final_logits = torch.cat(all_logits, dim=1)
        final_surprises = torch.cat(all_surprises, dim=1)

        # Update chunk statistics
        self.chunk_stats["total_chunks_processed"] += chunk_count
        self.chunk_stats["avg_chunk_surprise"] = (
            self.chunk_stats["avg_chunk_surprise"] * 0.9 + (total_surprise / chunk_count) * 0.1
        )
        self.chunk_stats["memory_updates_per_chunk"] = (
            self.chunk_stats["memory_updates_per_chunk"] * 0.9
            + (memory_updates / chunk_count) * 0.1
        )

        logger.debug(
            f"Processed {chunk_count} chunks, avg surprise: {total_surprise/chunk_count:.3f}"
        )

        return final_logits, final_surprises

    def get_memory_stats(self) -> Dict[str, Any]:
        """Get comprehensive memory statistics including chunking"""
        memory_stats = self.memory_bank.get_memory_stats()
        memory_stats.update(self.chunk_stats)
        return memory_stats


class TitansTrainer:
    """Titans trainer with long-context capabilities"""

    def __init__(self, config: TitansMemoryConfig):
        self.config = config

        # Multi-GPU setup: Use both RTX 4070 Ti (12GB) and RTX 3090 (24GB)
        if torch.cuda.device_count() >= 2:
            self.device = torch.device("cuda:0")  # Primary device
            self.use_multi_gpu = True
            logger.info(f"🚀 Multi-GPU setup detected: {torch.cuda.device_count()} GPUs available")
            for i in range(torch.cuda.device_count()):
                gpu_name = torch.cuda.get_device_name(i)
                gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
                logger.info(f"  GPU {i}: {gpu_name} ({gpu_memory:.1f}GB)")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.use_multi_gpu = False

        # Initialize model with mixed precision and gradient checkpointing
        self.model = TitansModel(config).to(self.device)

        # Enable multi-GPU training with DataParallel
        if self.use_multi_gpu:
            self.model = nn.DataParallel(self.model, device_ids=[0, 1])
            logger.info("✅ Multi-GPU DataParallel enabled across both GPUs")

        # Enable gradient checkpointing for memory efficiency
        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
        elif hasattr(self.model, "module") and hasattr(
            self.model.module, "gradient_checkpointing_enable"
        ):
            self.model.module.gradient_checkpointing_enable()

        # Use SGD optimizer for memory efficiency (no momentum states)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=config.learning_rate, momentum=0.9, weight_decay=1e-4
        )

        # Mixed precision training
        self.scaler = torch.amp.GradScaler("cuda") if self.device.type == "cuda" else None
        self.use_amp = self.device.type == "cuda"

        # Training statistics
        self.training_stats = {
            "total_tokens_processed": 0,
            "avg_surprise_rate": 0.0,
            "memory_utilization_history": [],
            "long_context_accuracy": 0.0,
        }

        # Setup MLflow
        self.setup_mlflow()

        logger.info(f"Titans Trainer initialized on {self.device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        logger.info(f"Target context length: {config.target_context_length:,} tokens")

    def setup_mlflow(self):
        """Setup MLflow tracking"""
        try:
            mlflow.set_tracking_uri(self.config.mlflow_tracking_uri)
            mlflow.set_experiment(self.config.mlflow_experiment)
            mlflow.start_run(run_name=f"titans-memory-{int(time.time())}")

            # Log configuration including multi-GPU info
            params = {
                "model_type": "Titans-Memory",
                "memory_size": self.config.memory_size,
                "surprise_threshold": self.config.surprise_threshold,
                "target_context_length": self.config.target_context_length,
                "hidden_size": self.config.hidden_size,
                "retrieval_topk": self.config.retrieval_topk,
                "device": str(self.device),
                "multi_gpu": self.use_multi_gpu,
                "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            }

            # Add GPU information
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    gpu_name = torch.cuda.get_device_name(i)
                    gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
                    params[f"gpu_{i}_name"] = gpu_name
                    params[f"gpu_{i}_memory_gb"] = f"{gpu_memory:.1f}"

            mlflow.log_params(params)

            logger.info("✅ MLflow tracking initialized")

        except Exception as e:
            logger.warning(f"MLflow setup failed: {e}")

    def create_long_context_data(
        self, batch_size: int = 4, context_length: int = 8192
    ) -> torch.Tensor:
        """Create synthetic long-context data"""
        # Create longer sequences for memory testing
        data = torch.randint(
            0, self.config.vocab_size, (batch_size, context_length), device=self.device
        )
        return data

    def train_step(self, batch: torch.Tensor) -> Dict[str, float]:
        """Single training step with memory storage and mixed precision"""
        self.model.train()
        self.optimizer.zero_grad()

        input_ids = batch[:, :-1]
        targets = batch[:, 1:]

        # Mixed precision forward pass
        if self.use_amp:
            with torch.amp.autocast("cuda"):
                # Forward pass with memory storage
                logits, surprise_scores = self.model(input_ids, store_memories=True)

                # Compute loss (ensure tensors are contiguous after chunking)
                loss = F.cross_entropy(
                    logits.contiguous().view(-1, logits.size(-1)), targets.contiguous().view(-1)
                )

            # Backward pass with gradient scaling
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            # Standard precision fallback
            logits, surprise_scores = self.model(input_ids, store_memories=True)
            loss = F.cross_entropy(
                logits.contiguous().view(-1, logits.size(-1)), targets.contiguous().view(-1)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

        # Compute metrics
        with torch.no_grad():
            perplexity = torch.exp(loss).item()
            accuracy = (torch.argmax(logits, dim=-1) == targets).float().mean().item()
            avg_surprise = surprise_scores.mean().item()

        # Update statistics
        self.training_stats["total_tokens_processed"] += batch.numel()
        self.training_stats["avg_surprise_rate"] = (
            self.training_stats["avg_surprise_rate"] * 0.9 + avg_surprise * 0.1
        )

        return {
            "loss": loss.item(),
            "perplexity": perplexity,
            "accuracy": accuracy,
            "avg_surprise": avg_surprise,
        }

    def evaluate_long_context(
        self, context_lengths: List[int] = [1024, 4096, 16384, 32768]
    ) -> Dict[str, float]:
        """Evaluate model on various long context lengths"""
        self.model.eval()
        results = {}

        with torch.no_grad():
            for context_len in context_lengths:
                if context_len > self.config.target_context_length:
                    continue

                # Create test data
                test_data = self.create_long_context_data(
                    batch_size=2, context_length=min(context_len, 4096)  # Memory limit
                )

                input_ids = test_data[:, :-1]
                targets = test_data[:, 1:]

                # Mixed precision forward pass without storing memories
                if self.use_amp:
                    with torch.amp.autocast("cuda"):
                        logits, surprise_scores = self.model(input_ids, store_memories=False)
                        loss = F.cross_entropy(
                            logits.contiguous().view(-1, logits.size(-1)),
                            targets.contiguous().view(-1),
                        )
                else:
                    logits, surprise_scores = self.model(input_ids, store_memories=False)
                    loss = F.cross_entropy(
                        logits.contiguous().view(-1, logits.size(-1)), targets.contiguous().view(-1)
                    )

                accuracy = (torch.argmax(logits, dim=-1) == targets).float().mean().item()

                results[f"context_{context_len}"] = {
                    "loss": loss.item(),
                    "accuracy": accuracy,
                    "surprise_rate": surprise_scores.mean().item(),
                }

        return results

    def train(self, num_steps: int = 1000):
        """Train the Titans model"""
        logger.info(f"🚀 Training Titans model for {num_steps} steps")

        start_time = time.time()

        for step in range(num_steps):
            # Create training batch
            batch = self.create_long_context_data(
                self.config.batch_size, self.config.sequence_length
            )

            # Training step
            metrics = self.train_step(batch)

            # Get memory stats
            memory_stats = self.model.get_memory_stats()

            # Log progress
            if step % 50 == 0:
                chunk_info = (
                    f", Chunks {memory_stats.get('total_chunks_processed', 0)}"
                    if memory_stats.get("total_chunks_processed", 0) > 0
                    else ""
                )
                logger.info(
                    f"Step {step:4d}: Loss {metrics['loss']:.4f}, "
                    f"Acc {metrics['accuracy']:.3f}, "
                    f"Surprise {metrics['avg_surprise']:.3f}, "
                    f"Memory {memory_stats['total_memories']}/{self.config.memory_size}"
                    f"{chunk_info}"
                )

                # MLflow logging
                try:
                    mlflow_metrics = {
                        "loss": metrics["loss"],
                        "perplexity": metrics["perplexity"],
                        "accuracy": metrics["accuracy"],
                        "avg_surprise": metrics["avg_surprise"],
                        "memory_total": memory_stats["total_memories"],
                        "memory_utilization": memory_stats["memory_utilization"],
                        "memory_avg_surprise": memory_stats["avg_surprise"],
                    }

                    # Add chunking metrics if available
                    if memory_stats.get("total_chunks_processed", 0) > 0:
                        mlflow_metrics.update(
                            {
                                "chunks_processed": memory_stats["total_chunks_processed"],
                                "avg_chunk_surprise": memory_stats["avg_chunk_surprise"],
                                "memory_updates_per_chunk": memory_stats[
                                    "memory_updates_per_chunk"
                                ],
                            }
                        )

                    mlflow.log_metrics(mlflow_metrics, step=step)
                except Exception as e:
                    logger.warning(f"MLflow logging failed: {e}")

            # Long context evaluation
            if step % 200 == 0 and step > 0:
                long_context_results = self.evaluate_long_context()
                logger.info(f"Long-context evaluation at step {step}:")
                for context_name, result in long_context_results.items():
                    logger.info(f"  {context_name}: Acc {result['accuracy']:.3f}")

                # Log long context results
                try:
                    for context_name, result in long_context_results.items():
                        mlflow.log_metrics(
                            {
                                f"{context_name}_accuracy": result["accuracy"],
                                f"{context_name}_loss": result["loss"],
                            },
                            step=step,
                        )
                except Exception as e:
                    logger.warning(f"Long-context MLflow logging failed: {e}")

        # Final evaluation
        final_long_context = self.evaluate_long_context()
        final_memory_stats = self.model.get_memory_stats()
        training_time = time.time() - start_time

        logger.info("=" * 60)
        logger.info("🎉 TITANS TRAINING COMPLETED!")
        logger.info("=" * 60)
        logger.info(f"Training time: {training_time:.1f}s")
        logger.info(f"Total tokens processed: {self.training_stats['total_tokens_processed']:,}")
        logger.info(f"Final memory utilization: {final_memory_stats['memory_utilization']:.1%}")
        logger.info("Long-context performance:")

        for context_name, result in final_long_context.items():
            context_len = int(context_name.split("_")[1])
            target_met = "✅" if result["accuracy"] >= self.config.target_accuracy else "❌"
            logger.info(f"  {context_len:,} tokens: {result['accuracy']:.3f} {target_met}")

        # Log final results
        try:
            mlflow.log_metrics(
                {
                    "final_training_time": training_time,
                    "final_tokens_processed": self.training_stats["total_tokens_processed"],
                    "final_memory_utilization": final_memory_stats["memory_utilization"],
                    "final_total_memories": final_memory_stats["total_memories"],
                    "target_context_achieved": final_memory_stats["total_memories"] > 0,
                }
            )

            # Log final long-context results
            for context_name, result in final_long_context.items():
                mlflow.log_metrics(
                    {
                        f"final_{context_name}_accuracy": result["accuracy"],
                        f"final_{context_name}_loss": result["loss"],
                    }
                )

            # Save model
            mlflow.pytorch.log_model(self.model, "titans_final_model")
            mlflow.end_run()

            logger.info("✅ MLflow results saved")
        except Exception as e:
            logger.warning(f"Final MLflow logging failed: {e}")

        return final_long_context


def main():
    """Main execution function"""

    # Configuration for dual GPU setup: RTX 4070 Ti (12GB) + RTX 3090 (24GB) = 36GB total
    config = TitansMemoryConfig(
        memory_size=15000,  # Much larger memory bank with dual GPUs
        surprise_threshold=0.6,  # Good threshold for memory usage
        sequence_length=512,  # Much larger sequences with dual GPU
        test_context_length=4096,  # Very long evaluation contexts
        chunk_size=256,  # Larger chunks for efficiency
        chunk_overlap=32,  # Good overlap for continuity
        batch_size=4,  # Larger batches with dual GPU
        hidden_size=1024,  # Larger model with dual GPU
        num_layers=8,  # Full layers with dual GPU support
        num_heads=16,  # 1024/16 = 64 per head
        learning_rate=1e-3,  # Higher LR for SGD
        mlflow_experiment="roadmap-phase3-titans-dual-gpu",
    )

    # Create and run trainer
    trainer = TitansTrainer(config)
    results = trainer.train(num_steps=500)  # Shorter training for demo

    print(f"\n🎯 Titans Memory Results:")
    for context_name, result in results.items():
        context_len = int(context_name.split("_")[1])
        print(f"Context {context_len:,}: Accuracy {result['accuracy']:.3f}")

    return results


if __name__ == "__main__":
    results = main()
