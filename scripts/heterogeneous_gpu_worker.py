#!/usr/bin/env python3
"""
Heterogeneous GPU Worker - Adapts batch size and model configuration based on GPU capabilities
"""

import logging
import pickle
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import mlflow
import numpy as np
import psutil
import pynvml
import redis
import torch
import torch.nn as nn
import torch.nn.functional as F

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class GPUProfile:
    """GPU capability profile"""

    name: str
    memory_gb: float
    compute_capability: Tuple[int, int]
    tensor_cores: bool
    optimal_batch_size: int
    optimal_sequence_length: int
    mixed_precision: bool
    memory_efficient_attention: bool
    gradient_checkpointing: bool


class GPUProfiler:
    """Detects and profiles GPU capabilities"""

    def __init__(self):
        pynvml.nvmlInit()

    def profile_gpu(self, device_id: int = 0) -> GPUProfile:
        """Profile GPU capabilities"""
        if not torch.cuda.is_available():
            raise RuntimeError("No GPU available")

        # Get GPU properties
        props = torch.cuda.get_device_properties(device_id)
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)

        # Get memory info
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        memory_gb = mem_info.total / (1024**3)

        # Determine GPU profile based on detected hardware
        gpu_name = props.name
        compute_capability = (props.major, props.minor)

        # RTX 3090 profile
        if "3090" in gpu_name or memory_gb > 20:
            return GPUProfile(
                name=gpu_name,
                memory_gb=memory_gb,
                compute_capability=compute_capability,
                tensor_cores=True,
                optimal_batch_size=16,  # Larger batch for 24GB
                optimal_sequence_length=512,
                mixed_precision=True,
                memory_efficient_attention=False,  # Plenty of memory
                gradient_checkpointing=False,
            )

        # RTX 4070 Ti profile
        elif "4070" in gpu_name or memory_gb > 10:
            return GPUProfile(
                name=gpu_name,
                memory_gb=memory_gb,
                compute_capability=compute_capability,
                tensor_cores=True,
                optimal_batch_size=8,  # Smaller batch for 12GB
                optimal_sequence_length=384,
                mixed_precision=True,
                memory_efficient_attention=True,  # Save memory
                gradient_checkpointing=True,  # Trade compute for memory
            )

        # Generic GPU profile
        else:
            return GPUProfile(
                name=gpu_name,
                memory_gb=memory_gb,
                compute_capability=compute_capability,
                tensor_cores=compute_capability >= (7, 0),
                optimal_batch_size=4,
                optimal_sequence_length=256,
                mixed_precision=compute_capability >= (7, 0),
                memory_efficient_attention=True,
                gradient_checkpointing=True,
            )

    def get_available_memory(self, device_id: int = 0) -> float:
        """Get available GPU memory in GB"""
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return mem_info.free / (1024**3)


class AdaptiveTitansModel(nn.Module):
    """Titans model that adapts to GPU capabilities"""

    def __init__(
        self,
        gpu_profile: GPUProfile,
        vocab_size: int = 50257,
        base_hidden_size: int = 768,
        base_num_layers: int = 12,
        base_memory_size: int = 10000,
    ):
        super().__init__()

        self.gpu_profile = gpu_profile

        # Adapt model size based on GPU memory
        if gpu_profile.memory_gb >= 20:  # RTX 3090
            self.hidden_size = base_hidden_size
            self.num_layers = base_num_layers
            self.memory_size = base_memory_size
            self.num_heads = 12
            self.ff_dim = 3072
        elif gpu_profile.memory_gb >= 10:  # RTX 4070 Ti
            self.hidden_size = int(base_hidden_size * 0.75)  # 576
            self.num_layers = int(base_num_layers * 0.75)  # 9
            self.memory_size = int(base_memory_size * 0.5)  # 5000
            self.num_heads = 8
            self.ff_dim = 2304
        else:  # Smaller GPUs
            self.hidden_size = base_hidden_size // 2  # 384
            self.num_layers = base_num_layers // 2  # 6
            self.memory_size = base_memory_size // 4  # 2500
            self.num_heads = 6
            self.ff_dim = 1536

        # Model components
        self.embedding = nn.Embedding(vocab_size, self.hidden_size)
        self.position_embedding = nn.Embedding(1024, self.hidden_size)

        # Memory bank
        self.memory_bank = nn.Parameter(torch.randn(self.memory_size, self.hidden_size) * 0.02)

        # Transformer layers with optional memory efficiency
        if gpu_profile.memory_efficient_attention:
            # Use Flash Attention or similar
            logger.info("Using memory-efficient attention")
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.hidden_size,
                nhead=self.num_heads,
                dim_feedforward=self.ff_dim,
                batch_first=True,
                activation="gelu",
            )
        else:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.hidden_size,
                nhead=self.num_heads,
                dim_feedforward=self.ff_dim,
                batch_first=True,
            )

        self.transformer = nn.TransformerEncoder(encoder_layer, self.num_layers)

        # Output layers
        self.ln_f = nn.LayerNorm(self.hidden_size)
        self.lm_head = nn.Linear(self.hidden_size, vocab_size)

        # Gradient checkpointing setup
        if gpu_profile.gradient_checkpointing:
            logger.info("Enabling gradient checkpointing")
            self.transformer.gradient_checkpointing = True

        self._init_weights()

    def _init_weights(self):
        """Initialize weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                torch.nn.init.zeros_(module.bias)
                torch.nn.init.ones_(module.weight)

    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with adaptive memory retrieval"""
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Token and position embeddings
        token_embeds = self.embedding(input_ids)
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        position_embeds = self.position_embedding(position_ids)

        x = token_embeds + position_embeds

        # Memory retrieval (adaptive top-k based on GPU memory)
        if self.gpu_profile.memory_gb >= 20:
            top_k = 32  # More memory lookups for RTX 3090
        elif self.gpu_profile.memory_gb >= 10:
            top_k = 16  # Moderate for RTX 4070 Ti
        else:
            top_k = 8  # Conservative for smaller GPUs

        # Compute memory similarities
        x_flat = x.view(-1, self.hidden_size)
        similarities = torch.matmul(x_flat, self.memory_bank.t())
        top_values, top_indices = similarities.topk(top_k, dim=-1)

        # Attention-weighted memory aggregation
        attention_weights = F.softmax(top_values, dim=-1)
        retrieved_memories = self.memory_bank[top_indices]
        memory_context = (attention_weights.unsqueeze(-1) * retrieved_memories).sum(dim=1)
        memory_context = memory_context.view(batch_size, seq_len, self.hidden_size)

        # Combine with input
        x = x + 0.1 * memory_context

        # Transformer processing
        if self.gpu_profile.gradient_checkpointing:
            # Use checkpointing for memory efficiency
            x = torch.utils.checkpoint.checkpoint(self.transformer, x)
        else:
            x = self.transformer(x)

        # Output processing
        x = self.ln_f(x)
        logits = self.lm_head(x)

        # Compute memory utilization score
        memory_score = top_values.mean()

        return logits, memory_score


class HeterogeneousGPUWorker:
    """Worker that adapts to different GPU capabilities"""

    def __init__(self, worker_id: str, device: str = "cuda:0"):
        self.worker_id = worker_id
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.redis_client = redis.Redis(host="redis-service", port=6379, decode_responses=False)

        # Profile GPU
        self.gpu_profiler = GPUProfiler()
        if torch.cuda.is_available():
            device_id = int(device.split(":")[-1])
            self.gpu_profile = self.gpu_profiler.profile_gpu(device_id)
            logger.info(f"GPU Profile: {self.gpu_profile}")

            # Store GPU info in Redis
            self.redis_client.hset("worker_gpu_info", worker_id, self.gpu_profile.name)
            self.redis_client.hset("worker_gpu_memory", worker_id, str(self.gpu_profile.memory_gb))
        else:
            # CPU fallback
            self.gpu_profile = GPUProfile(
                name="CPU",
                memory_gb=psutil.virtual_memory().total / (1024**3),
                compute_capability=(0, 0),
                tensor_cores=False,
                optimal_batch_size=1,
                optimal_sequence_length=128,
                mixed_precision=False,
                memory_efficient_attention=True,
                gradient_checkpointing=True,
            )

        self.model = None
        self.optimizer = None
        self.scaler = None

    def initialize_model(self, checkpoint_id: Optional[str] = None):
        """Initialize model adapted to GPU capabilities"""
        self.model = AdaptiveTitansModel(self.gpu_profile).to(self.device)

        # Adaptive learning rate based on GPU
        if self.gpu_profile.memory_gb >= 20:
            lr = 1e-4  # Standard LR for RTX 3090
        else:
            lr = 5e-5  # Lower LR for smaller GPUs

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95)
        )

        # Mixed precision setup
        if self.gpu_profile.mixed_precision and torch.cuda.is_available():
            self.scaler = torch.cuda.amp.GradScaler()
            logger.info("Mixed precision training enabled")

        # Load checkpoint if provided
        if checkpoint_id:
            self._load_checkpoint(checkpoint_id)

        # Log model configuration
        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Model initialized: {total_params:,} parameters")
        logger.info(
            f"Configuration: hidden_size={self.model.hidden_size}, "
            f"layers={self.model.num_layers}, memory_size={self.model.memory_size}"
        )

    def _load_checkpoint(self, checkpoint_id: str):
        """Load checkpoint with adaptation"""
        checkpoint_data = self.redis_client.get(f"checkpoint:{checkpoint_id}")
        if checkpoint_data:
            state_dict = pickle.loads(checkpoint_data)

            # Handle model size differences
            model_state = self.model.state_dict()
            adapted_state = {}

            for key, value in state_dict.items():
                clean_key = key.replace("model.", "")

                if clean_key in model_state:
                    if value.shape == model_state[clean_key].shape:
                        adapted_state[clean_key] = value
                    else:
                        logger.warning(
                            f"Shape mismatch for {clean_key}: "
                            f"{value.shape} vs {model_state[clean_key].shape}"
                        )
                        # Could implement shape adaptation here

            self.model.load_state_dict(adapted_state, strict=False)
            logger.info(
                f"Loaded checkpoint: {checkpoint_id} "
                f"({len(adapted_state)}/{len(model_state)} parameters)"
            )

    def adaptive_batch_processing(self, work_unit) -> Dict:
        """Process work unit with adaptive batching"""
        total_loss = 0
        total_memory_score = 0
        batches_processed = 0

        # Adaptive batch configuration
        batch_size = self.gpu_profile.optimal_batch_size
        seq_length = self.gpu_profile.optimal_sequence_length

        # Monitor GPU memory
        if torch.cuda.is_available():
            initial_memory = self.gpu_profiler.get_available_memory()
            logger.info(f"Available GPU memory: {initial_memory:.1f}GB")

        for batch_idx in range(work_unit.batch_start, work_unit.batch_end):
            # Generate batch data
            input_ids = torch.randint(0, 50257, (batch_size, seq_length)).to(self.device)
            targets = torch.cat([input_ids[:, 1:], input_ids[:, :1]], dim=1)

            # Adaptive processing based on available memory
            if torch.cuda.is_available():
                current_memory = self.gpu_profiler.get_available_memory()
                if current_memory < 1.0:  # Less than 1GB free
                    logger.warning(f"Low GPU memory: {current_memory:.1f}GB")
                    # Reduce batch size
                    batch_size = max(1, batch_size // 2)
                    torch.cuda.empty_cache()

            self.optimizer.zero_grad()

            # Forward pass with mixed precision if available
            if self.scaler and self.gpu_profile.mixed_precision:
                with torch.cuda.amp.autocast():
                    logits, memory_score = self.model(input_ids)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

                self.scaler.scale(loss).backward()

                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits, memory_score = self.model(input_ids)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

            total_loss += loss.item()
            total_memory_score += memory_score.item()
            batches_processed += 1

        # Calculate metrics
        avg_loss = total_loss / batches_processed
        avg_memory_score = total_memory_score / batches_processed
        perplexity = min(torch.exp(torch.tensor(avg_loss)).item(), 1000)

        # GPU-specific metrics
        metrics = {
            "loss": avg_loss,
            "perplexity": perplexity,
            "memory_score": avg_memory_score,
            "worker": self.worker_id,
            "gpu_name": self.gpu_profile.name,
            "gpu_memory_gb": self.gpu_profile.memory_gb,
            "batch_size": batch_size,
            "seq_length": seq_length,
            "mixed_precision": self.gpu_profile.mixed_precision,
        }

        if torch.cuda.is_available():
            metrics["gpu_memory_used_gb"] = torch.cuda.max_memory_allocated(self.device) / (
                1024**3
            )
            torch.cuda.reset_peak_memory_stats(self.device)

        return metrics

    def run(self):
        """Main worker loop"""
        mlflow.set_tracking_uri("http://<gpu-host>:30500")
        mlflow.set_experiment("heterogeneous-gpu-training")

        # Log GPU configuration
        mlflow.log_params(
            {
                "worker_id": self.worker_id,
                "gpu_name": self.gpu_profile.name,
                "gpu_memory_gb": self.gpu_profile.memory_gb,
                "compute_capability": f"{self.gpu_profile.compute_capability[0]}.{self.gpu_profile.compute_capability[1]}",
                "mixed_precision": self.gpu_profile.mixed_precision,
                "optimal_batch_size": self.gpu_profile.optimal_batch_size,
                "optimal_seq_length": self.gpu_profile.optimal_sequence_length,
            }
        )

        self.initialize_model()

        while True:
            try:
                # Pull work from queue
                work_data = self.redis_client.rpop("work_queue")

                if work_data:
                    work = pickle.loads(work_data)
                    work.assigned_to = self.worker_id
                    work.started_at = time.time()

                    # Process with adaptive batching
                    metrics = self.adaptive_batch_processing(work)

                    work.metrics = metrics
                    work.completed_at = time.time()

                    # Save checkpoint
                    state_dict = {f"model.{k}": v.cpu() for k, v in self.model.state_dict().items()}
                    checkpoint_data = pickle.dumps(state_dict)
                    self.redis_client.set(f"checkpoint:{work.id}", checkpoint_data)

                    # Mark complete
                    self.redis_client.set(f"completed:{work.id}", pickle.dumps(work))

                    # Log metrics
                    mlflow.log_metrics(metrics)

                    logger.info(
                        f"Completed {work.id}: loss={metrics['loss']:.4f}, "
                        f"GPU: {metrics['gpu_name']}, "
                        f"memory used: {metrics.get('gpu_memory_used_gb', 0):.1f}GB"
                    )
                else:
                    time.sleep(5)

            except Exception as e:
                logger.error(f"Error in worker: {e}")
                time.sleep(10)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    worker = HeterogeneousGPUWorker(args.worker_id, args.device)
    worker.run()
