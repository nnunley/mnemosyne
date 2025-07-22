#!/usr/bin/env python3
"""
ByteDance PMA Production Enhanced
Complete implementation with:
- MLflow integration and comprehensive tracking
- Automatic OOM recovery mechanisms
- Fault tolerance and graceful degradation
- Memory monitoring and adaptive configuration
"""

import json
import logging
import multiprocessing as mp
import os
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from tqdm import tqdm
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

# MLflow integration
try:
    import mlflow
    import mlflow.pytorch

    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print("⚠️ MLflow not available - training will continue without tracking")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("/tmp/pma_enhanced_training.log"),
    ],
)


@dataclass
class RecoveryState:
    """Track recovery state for each GPU"""

    gpu_id: int
    attempts: int = 0
    original_batch_size: int = 16
    current_batch_size: int = 16
    mixed_precision_enabled: bool = True
    gradient_accumulation_steps: int = 2
    sequence_length: int = 512
    last_successful_step: int = 0
    memory_usage_history: List[float] = None

    def __post_init__(self):
        if self.memory_usage_history is None:
            self.memory_usage_history = []


class PMAEnhancedConfig:
    """Enhanced configuration with recovery and monitoring"""

    # Model architecture
    model_config = {
        "vocab_size": 50257,
        "n_positions": 1024,
        "n_ctx": 1024,
        "n_embd": 1024,
        "n_layer": 16,
        "n_head": 16,
        "activation_function": "gelu_new",
        "resid_pdrop": 0.1,
        "embd_pdrop": 0.1,
        "attn_pdrop": 0.1,
        "use_cache": False,
    }

    # Training settings
    training_config = {
        "batch_size": 16,  # Per GPU - will be adjusted automatically
        "learning_rate": 5e-4,
        "weight_decay": 0.01,
        "warmup_steps": 100,
        "max_steps": 1000,
        "gradient_accumulation_steps": 2,
        "gradient_checkpointing": True,
        "mixed_precision": True,
        "clip_grad_norm": 1.0,
    }

    # PMA specific
    pma_config = {
        "num_gpus": 2,
        "merge_frequency": 100,
        "merge_strategy": "ema",
        "ema_decay": 0.999,
        "save_frequency": 200,
        "checkpoint_dir": "/fast/pma_checkpoints_enhanced",
        "constant_lr_steps": 50,
        "enable_recovery": True,
    }

    # Recovery and monitoring
    recovery_config = {
        "enable_auto_recovery": True,
        "max_recovery_attempts": 3,
        "memory_threshold": 0.85,  # Trigger preemptive adjustment at 85%
        "critical_memory_threshold": 0.95,  # Emergency threshold
        "batch_size_reduction_factor": 0.6,  # Reduce by 40% each attempt
        "min_batch_size": 1,
        "memory_check_frequency": 10,  # Check every N steps
        "recovery_strategies": [
            "reduce_batch_size",
            "disable_mixed_precision",
            "increase_gradient_accumulation",
            "reduce_sequence_length",
        ],
        "graceful_degradation": True,  # Continue with remaining GPUs
    }

    # Dataset
    dataset_config = {
        "name": "wikitext",
        "subset": "wikitext-103-raw-v1",
        "max_length": 512,
        "num_samples": 10000,
    }

    # MLflow tracking
    mlflow_config = {
        "tracking_uri": "http://mlflow-server.mlflow.svc.cluster.local:5000",
        "experiment_name": "bytedance-pma-production-enhanced",
        "run_name": f'pma_enhanced_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
        "log_frequency": 50,
        "log_model_checkpoints": True,
        "log_gpu_metrics": True,
        "log_recovery_events": True,
    }


def setup_mlflow(config: PMAEnhancedConfig, logger: logging.Logger) -> Optional[object]:
    """Setup MLflow tracking"""
    if not MLFLOW_AVAILABLE:
        logger.warning("MLflow not available - skipping tracking setup")
        return None

    try:
        mlflow.set_tracking_uri(config.mlflow_config["tracking_uri"])
        mlflow.set_experiment(config.mlflow_config["experiment_name"])

        run = mlflow.start_run(run_name=config.mlflow_config["run_name"])

        # Log configuration parameters
        mlflow.log_params(
            {
                "model_architecture": f"GPT-2 {config.model_config['n_embd']}×{config.model_config['n_layer']}",
                "num_parameters": f"{(config.model_config['n_embd'] * config.model_config['n_layer'] * 4) / 1e6:.0f}M",
                "num_gpus": config.pma_config["num_gpus"],
                "batch_size_per_gpu": config.training_config["batch_size"],
                "total_steps": config.training_config["max_steps"],
                "merge_strategy": config.pma_config["merge_strategy"],
                "merge_frequency": config.pma_config["merge_frequency"],
                "learning_rate": config.training_config["learning_rate"],
                "gradient_checkpointing": config.training_config["gradient_checkpointing"],
                "mixed_precision": config.training_config["mixed_precision"],
                "recovery_enabled": config.recovery_config["enable_auto_recovery"],
                "max_recovery_attempts": config.recovery_config["max_recovery_attempts"],
            }
        )

        logger.info(f"✅ MLflow tracking initialized: {config.mlflow_config['tracking_uri']}")
        return run

    except Exception as e:
        logger.error(f"Failed to setup MLflow: {e}")
        return None


def monitor_gpu_memory(gpu_id: int) -> Dict[str, float]:
    """Monitor comprehensive GPU memory metrics"""
    if not torch.cuda.is_available():
        return {"usage_ratio": 0.0, "allocated_gb": 0.0, "reserved_gb": 0.0, "free_gb": 0.0}

    device_props = torch.cuda.get_device_properties(gpu_id)
    allocated = torch.cuda.memory_allocated(gpu_id)
    reserved = torch.cuda.memory_reserved(gpu_id)
    total = device_props.total_memory

    return {
        "usage_ratio": allocated / total,
        "allocated_gb": allocated / (1024**3),
        "reserved_gb": reserved / (1024**3),
        "free_gb": (total - allocated) / (1024**3),
        "total_gb": total / (1024**3),
    }


def apply_recovery_strategy(
    recovery_state: RecoveryState, strategy: str, logger: logging.Logger
) -> bool:
    """Apply a specific recovery strategy"""

    if strategy == "reduce_batch_size":
        new_size = max(1, int(recovery_state.current_batch_size * 0.6))
        if new_size < recovery_state.current_batch_size:
            recovery_state.current_batch_size = new_size
            logger.info(f"📉 GPU {recovery_state.gpu_id}: Reduced batch size to {new_size}")
            return True

    elif strategy == "disable_mixed_precision":
        if recovery_state.mixed_precision_enabled:
            recovery_state.mixed_precision_enabled = False
            logger.info(f"🔧 GPU {recovery_state.gpu_id}: Disabled mixed precision")
            return True

    elif strategy == "increase_gradient_accumulation":
        recovery_state.gradient_accumulation_steps *= 2
        logger.info(
            f"📈 GPU {recovery_state.gpu_id}: Increased gradient accumulation to {recovery_state.gradient_accumulation_steps}"
        )
        return True

    elif strategy == "reduce_sequence_length":
        new_length = max(128, int(recovery_state.sequence_length * 0.75))
        if new_length < recovery_state.sequence_length:
            recovery_state.sequence_length = new_length
            logger.info(f"✂️ GPU {recovery_state.gpu_id}: Reduced sequence length to {new_length}")
            return True

    return False


def log_recovery_event(run, gpu_id: int, event_type: str, details: Dict):
    """Log recovery events to MLflow"""
    if run and MLFLOW_AVAILABLE:
        try:
            mlflow.log_metrics(
                {
                    f"recovery_events_gpu{gpu_id}": 1,
                    f"recovery_attempts_gpu{gpu_id}": details.get("attempt", 0),
                }
            )

            mlflow.log_params(
                {
                    f"recovery_strategy_gpu{gpu_id}": details.get("strategy", "unknown"),
                    f"recovery_trigger_gpu{gpu_id}": event_type,
                }
            )
        except Exception as e:
            logging.getLogger("MLflow").warning(f"Failed to log recovery event: {e}")


def recover_from_failure(
    recovery_state: RecoveryState,
    config: PMAEnhancedConfig,
    error_type: str,
    logger: logging.Logger,
    run=None,
) -> bool:
    """Comprehensive recovery from GPU failure"""

    recovery_state.attempts += 1
    logger.warning(f"🚨 GPU {recovery_state.gpu_id} failure detected: {error_type}")
    logger.info(
        f"🔄 Recovery attempt {recovery_state.attempts}/{config.recovery_config['max_recovery_attempts']}"
    )

    if recovery_state.attempts > config.recovery_config["max_recovery_attempts"]:
        logger.error(f"❌ GPU {recovery_state.gpu_id}: Maximum recovery attempts exceeded")
        return False

    # Clear GPU memory
    torch.cuda.empty_cache()
    time.sleep(2)  # Allow memory to clear

    # Apply recovery strategies
    strategies = config.recovery_config["recovery_strategies"]
    strategy_applied = False

    for strategy in strategies:
        if apply_recovery_strategy(recovery_state, strategy, logger):
            log_recovery_event(
                run,
                recovery_state.gpu_id,
                error_type,
                {"attempt": recovery_state.attempts, "strategy": strategy},
            )
            strategy_applied = True
            break

    if not strategy_applied:
        logger.error(f"❌ GPU {recovery_state.gpu_id}: No recovery strategies available")
        return False

    logger.info(f"✅ GPU {recovery_state.gpu_id}: Recovery strategy applied, restarting training")
    return True


def setup_gpu_training_enhanced(
    gpu_id: int, config: PMAEnhancedConfig, recovery_state: RecoveryState
) -> Tuple[torch.device, logging.Logger]:
    """Enhanced GPU setup with recovery state"""

    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")

    logger = logging.getLogger(f"GPU{gpu_id}")
    logger.info(
        f"🚀 Initializing enhanced training on GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}"
    )

    # Log initial GPU memory
    memory_info = monitor_gpu_memory(gpu_id)
    logger.info(
        f"💾 Initial GPU memory: {memory_info['allocated_gb']:.1f}GB allocated, {memory_info['free_gb']:.1f}GB free"
    )

    # Set random seed for diversity
    torch.manual_seed(42 + gpu_id * 100)
    np.random.seed(42 + gpu_id * 100)

    return device, logger


def create_model_and_optimizer_enhanced(
    config: PMAEnhancedConfig, recovery_state: RecoveryState, device: torch.device
) -> Tuple[nn.Module, torch.optim.Optimizer, object, object]:
    """Create model with recovery configuration"""

    # Adjust model config based on recovery state
    model_config = GPT2Config(**config.model_config)
    if recovery_state.sequence_length != config.dataset_config["max_length"]:
        model_config.n_positions = recovery_state.sequence_length
        model_config.n_ctx = recovery_state.sequence_length

    model = GPT2LMHeadModel(model_config).to(device)

    if config.training_config["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()

    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Model created with {params/1e6:.1f}M parameters")

    optimizer = AdamW(
        model.parameters(),
        lr=config.training_config["learning_rate"],
        weight_decay=config.training_config["weight_decay"],
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    # Scheduler
    def lr_lambda(step):
        if step < config.pma_config["constant_lr_steps"]:
            return 1.0
        progress = (step - config.pma_config["constant_lr_steps"]) / (
            config.training_config["max_steps"] - config.pma_config["constant_lr_steps"]
        )
        return max(0.1, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Mixed precision scaler
    scaler = None
    if recovery_state.mixed_precision_enabled:
        scaler = GradScaler()

    return model, optimizer, scheduler, scaler


def train_single_gpu_enhanced(
    gpu_id: int,
    config: PMAEnhancedConfig,
    barrier: mp.Barrier,
    merge_ready_queue: mp.Queue,
    merge_complete_event: mp.Event,
    shutdown_event: mp.Event,
    failed_gpus_set: mp.Manager().set(),
    run=None,
):
    """Enhanced single GPU training with recovery"""

    recovery_state = RecoveryState(gpu_id)
    max_attempts = config.recovery_config["max_recovery_attempts"]

    while recovery_state.attempts <= max_attempts:
        try:
            # Setup
            device, logger = setup_gpu_training_enhanced(gpu_id, config, recovery_state)

            # Create tokenizer
            tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
            tokenizer.pad_token = tokenizer.eos_token

            # Create model with current recovery configuration
            model, optimizer, scheduler, scaler = create_model_and_optimizer_enhanced(
                config, recovery_state, device
            )

            # Load data with current sequence length
            batches = load_and_prepare_data_enhanced(
                config, recovery_state, tokenizer, device, logger
            )

            # Setup checkpointing
            checkpoint_dir = Path(config.pma_config["checkpoint_dir"]) / f"gpu{gpu_id}"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            # Training state
            global_step = recovery_state.last_successful_step
            epoch = 0
            total_loss = 0
            tokens_processed = 0
            start_time = time.time()

            logger.info(f"🏃 Starting enhanced training loop from step {global_step}")
            model.train()

            # Main training loop
            step_count = 0
            while global_step < config.training_config["max_steps"] and not shutdown_event.is_set():
                for batch_idx, batch in enumerate(batches):
                    if global_step >= config.training_config["max_steps"]:
                        break

                    # Memory monitoring
                    if step_count % config.recovery_config["memory_check_frequency"] == 0:
                        memory_info = monitor_gpu_memory(gpu_id)
                        recovery_state.memory_usage_history.append(memory_info["usage_ratio"])

                        # Preemptive memory management
                        if memory_info["usage_ratio"] > config.recovery_config["memory_threshold"]:
                            logger.warning(
                                f"⚠️ GPU {gpu_id} memory usage: {memory_info['usage_ratio']:.2f}"
                            )

                            if (
                                memory_info["usage_ratio"]
                                > config.recovery_config["critical_memory_threshold"]
                            ):
                                raise torch.cuda.OutOfMemoryError("Preemptive OOM prevention")

                    # Forward pass
                    use_mixed_precision = (
                        recovery_state.mixed_precision_enabled and scaler is not None
                    )

                    if use_mixed_precision:
                        with autocast():
                            outputs = model(batch, labels=batch)
                            loss = outputs.loss / recovery_state.gradient_accumulation_steps
                    else:
                        outputs = model(batch, labels=batch)
                        loss = outputs.loss / recovery_state.gradient_accumulation_steps

                    # Backward pass
                    if scaler and use_mixed_precision:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    # Gradient accumulation and optimization
                    if (batch_idx + 1) % recovery_state.gradient_accumulation_steps == 0:
                        # Gradient clipping
                        if scaler and use_mixed_precision:
                            scaler.unscale_(optimizer)

                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), config.training_config["clip_grad_norm"]
                        )

                        # Optimizer step
                        if scaler and use_mixed_precision:
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            optimizer.step()

                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)

                        # Update metrics
                        global_step += 1
                        step_count += 1
                        recovery_state.last_successful_step = global_step
                        total_loss += loss.item() * recovery_state.gradient_accumulation_steps
                        tokens_processed += batch.numel()

                        # Logging and MLflow tracking
                        if global_step % config.mlflow_config["log_frequency"] == 0:
                            avg_loss = total_loss / step_count if step_count > 0 else loss.item()
                            perplexity = np.exp(min(avg_loss, 10))
                            elapsed = (time.time() - start_time) / 60
                            tokens_per_sec = (
                                tokens_processed / (time.time() - start_time)
                                if time.time() > start_time
                                else 0
                            )
                            current_lr = scheduler.get_last_lr()[0]

                            memory_info = monitor_gpu_memory(gpu_id)

                            logger.info(
                                f"Step {global_step}/{config.training_config['max_steps']}: "
                                f"Loss {avg_loss:.4f}, PPL {perplexity:.2f}, "
                                f"LR {current_lr:.6f}, Tokens/s {tokens_per_sec:.0f}, "
                                f"GPU {memory_info['allocated_gb']:.1f}/{memory_info['total_gb']:.1f}GB, "
                                f"Time {elapsed:.1f}m, BS {recovery_state.current_batch_size}"
                            )

                            # MLflow logging
                            if run and MLFLOW_AVAILABLE:
                                try:
                                    mlflow.log_metrics(
                                        {
                                            f"loss_gpu{gpu_id}": avg_loss,
                                            f"perplexity_gpu{gpu_id}": perplexity,
                                            f"tokens_per_sec_gpu{gpu_id}": tokens_per_sec,
                                            f"learning_rate_gpu{gpu_id}": current_lr,
                                            f"gpu_memory_allocated_gb_gpu{gpu_id}": memory_info[
                                                "allocated_gb"
                                            ],
                                            f"gpu_memory_usage_ratio_gpu{gpu_id}": memory_info[
                                                "usage_ratio"
                                            ],
                                            f"batch_size_gpu{gpu_id}": recovery_state.current_batch_size,
                                            f"recovery_attempts_gpu{gpu_id}": recovery_state.attempts,
                                        },
                                        step=global_step,
                                    )
                                except Exception as e:
                                    logger.warning(f"MLflow logging failed: {e}")

                        # Checkpointing and merging
                        if global_step % config.pma_config["merge_frequency"] == 0:
                            checkpoint = {
                                "model_state_dict": model.state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(),
                                "scheduler_state_dict": scheduler.state_dict(),
                                "global_step": global_step,
                                "loss": avg_loss,
                                "perplexity": perplexity,
                                "gpu_id": gpu_id,
                                "recovery_state": recovery_state,
                                "config": config.__dict__,
                            }

                            checkpoint_path = checkpoint_dir / f"checkpoint_step{global_step}.pt"
                            torch.save(checkpoint, checkpoint_path)
                            logger.info(f"💾 Saved enhanced checkpoint at step {global_step}")

                            # Signal for merge if other GPUs are still active
                            if len(failed_gpus_set) < config.pma_config["num_gpus"] - 1:
                                merge_ready_queue.put((gpu_id, global_step))
                                merge_complete_event.wait()
                                merge_complete_event.clear()

                                # Load merged weights
                                merged_path = (
                                    Path(config.pma_config["checkpoint_dir"])
                                    / "merged"
                                    / f"merged_step{global_step}.pt"
                                )
                                if merged_path.exists():
                                    logger.info(f"📥 Loading merged weights from step {global_step}")
                                    merged_checkpoint = torch.load(
                                        merged_path, map_location=device, weights_only=False
                                    )
                                    model.load_state_dict(merged_checkpoint["model_state_dict"])
                            else:
                                logger.info(
                                    f"🔄 Single GPU mode - skipping merge at step {global_step}"
                                )

                epoch += 1

            # Training completed successfully
            final_time = (time.time() - start_time) / 60
            final_loss = total_loss / step_count if step_count > 0 else float("inf")
            final_perplexity = np.exp(min(final_loss, 10))
            avg_tokens_per_sec = (
                tokens_processed / (time.time() - start_time) if time.time() > start_time else 0
            )

            logger.info("=" * 80)
            logger.info(f"✅ GPU {gpu_id} Enhanced Training Completed!")
            logger.info(f"   Total steps: {global_step}")
            logger.info(f"   Final loss: {final_loss:.4f}")
            logger.info(f"   Final perplexity: {final_perplexity:.2f}")
            logger.info(f"   Total time: {final_time:.1f} minutes")
            logger.info(f"   Average tokens/sec: {avg_tokens_per_sec:.0f}")
            logger.info(f"   Recovery attempts: {recovery_state.attempts}")
            logger.info("=" * 80)

            # Log final metrics to MLflow
            if run and MLFLOW_AVAILABLE:
                try:
                    mlflow.log_metrics(
                        {
                            f"final_loss_gpu{gpu_id}": final_loss,
                            f"final_perplexity_gpu{gpu_id}": final_perplexity,
                            f"total_steps_gpu{gpu_id}": global_step,
                            f"total_tokens_gpu{gpu_id}": tokens_processed,
                            f"avg_tokens_per_sec_gpu{gpu_id}": avg_tokens_per_sec,
                            f"training_time_minutes_gpu{gpu_id}": final_time,
                            f"total_recovery_attempts_gpu{gpu_id}": recovery_state.attempts,
                        }
                    )
                except Exception as e:
                    logger.warning(f"Final MLflow logging failed: {e}")

            return  # Successful completion

        except torch.cuda.OutOfMemoryError as e:
            logger.error(f"💥 GPU {gpu_id} CUDA OOM: {str(e)}")

            if recover_from_failure(recovery_state, config, "CUDA_OOM", logger, run):
                continue  # Retry with recovery configuration
            else:
                break  # Max attempts exceeded

        except Exception as e:
            logger.error(f"💥 GPU {gpu_id} unexpected error: {str(e)}")
            if recover_from_failure(recovery_state, config, "UNEXPECTED_ERROR", logger, run):
                continue  # Retry with recovery configuration
            else:
                break  # Max attempts exceeded

    # If we reach here, GPU has failed permanently
    logger.error(f"❌ GPU {gpu_id} failed permanently after {recovery_state.attempts} attempts")
    failed_gpus_set.add(gpu_id)


def load_and_prepare_data_enhanced(
    config: PMAEnhancedConfig,
    recovery_state: RecoveryState,
    tokenizer,
    device: torch.device,
    logger: logging.Logger,
) -> List[torch.Tensor]:
    """Load data with recovery-adjusted parameters"""

    logger.info("📚 Loading dataset with enhanced configuration...")

    # Load WikiText-103
    dataset = load_dataset(
        config.dataset_config["name"],
        config.dataset_config["subset"],
        split="train",
        streaming=True,
    )

    # Collect texts
    texts = []
    for i, example in enumerate(dataset):
        if len(texts) >= config.dataset_config["num_samples"]:
            break
        if example["text"] and len(example["text"].strip()) > 100:
            texts.append(example["text"])

    logger.info(f"Collected {len(texts)} text samples")

    # Tokenize with recovery-adjusted sequence length
    max_length = recovery_state.sequence_length
    logger.info(f"🔤 Tokenizing with max_length={max_length}...")

    all_input_ids = []
    for text in tqdm(texts, desc="Tokenizing"):
        encoding = tokenizer(
            text, truncation=True, max_length=max_length, padding=False, return_tensors="pt"
        )
        input_ids = encoding["input_ids"].squeeze()

        if len(input_ids) >= 50:
            all_input_ids.append(input_ids)

    # Create batches with recovery-adjusted batch size
    batch_size = recovery_state.current_batch_size
    logger.info(f"Creating batches with batch_size={batch_size}")

    batches = []
    for i in range(0, len(all_input_ids), batch_size):
        batch_ids = all_input_ids[i : i + batch_size]

        if len(batch_ids) < batch_size:
            while len(batch_ids) < batch_size:
                batch_ids.append(all_input_ids[i % len(all_input_ids)])

        # Pad sequences
        max_len = max(len(seq) for seq in batch_ids)
        padded_batch = []

        for seq in batch_ids:
            if len(seq) < max_len:
                padding = torch.full((max_len - len(seq),), tokenizer.pad_token_id)
                padded = torch.cat([seq, padding])
            else:
                padded = seq[:max_len]
            padded_batch.append(padded)

        batch_tensor = torch.stack(padded_batch).to(device)
        batches.append(batch_tensor)

    logger.info(f"Created {len(batches)} batches")
    return batches


def fault_tolerant_merge(
    config: PMAEnhancedConfig,
    step: int,
    active_gpus: Set[int],
    failed_gpus: Set[int],
    logger: logging.Logger,
    run=None,
):
    """Enhanced merge with fault tolerance"""

    available_gpus = active_gpus - failed_gpus
    logger.info(f"🔀 Enhanced merge at step {step} with GPUs: {list(available_gpus)}")

    if failed_gpus:
        logger.warning(f"⚠️ Failed GPUs: {list(failed_gpus)} - continuing with available GPUs")

    checkpoint_dir = Path(config.pma_config["checkpoint_dir"])
    merged_dir = checkpoint_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)

    # Load available checkpoints
    checkpoints = []
    for gpu_id in available_gpus:
        checkpoint_path = checkpoint_dir / f"gpu{gpu_id}" / f"checkpoint_step{step}.pt"
        if checkpoint_path.exists():
            try:
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                checkpoints.append(checkpoint)
                logger.info(f"✅ Loaded checkpoint from GPU {gpu_id}: loss={checkpoint['loss']:.4f}")
            except Exception as e:
                logger.error(f"❌ Failed to load checkpoint from GPU {gpu_id}: {e}")
        else:
            logger.warning(f"⚠️ Missing checkpoint from GPU {gpu_id}")

    if len(checkpoints) == 0:
        logger.error("❌ No checkpoints available for merge")
        return None

    if len(checkpoints) == 1:
        logger.info("ℹ️ Single checkpoint available - using as-is")
        merged_checkpoint = checkpoints[0].copy()
        merged_checkpoint["merge_strategy"] = "single_gpu"
    else:
        # Perform merge with available checkpoints
        strategy = config.pma_config["merge_strategy"]
        logger.info(f"🔀 Merging {len(checkpoints)} checkpoints using {strategy}")

        if strategy == "sma":
            merged_state_dict = {}
            for key in checkpoints[0]["model_state_dict"].keys():
                tensors = [ckpt["model_state_dict"][key] for ckpt in checkpoints]
                merged_state_dict[key] = torch.stack(tensors).mean(dim=0)

        elif strategy == "ema":
            prev_merged_path = (
                merged_dir / f'merged_step{step - config.pma_config["merge_frequency"]}.pt'
            )

            if prev_merged_path.exists():
                prev_merged = torch.load(prev_merged_path, map_location="cpu", weights_only=False)
                decay = config.pma_config["ema_decay"]

                current_avg = {}
                for key in checkpoints[0]["model_state_dict"].keys():
                    tensors = [ckpt["model_state_dict"][key] for ckpt in checkpoints]
                    current_avg[key] = torch.stack(tensors).mean(dim=0)

                merged_state_dict = {}
                for key in current_avg.keys():
                    merged_state_dict[key] = (
                        decay * prev_merged["model_state_dict"][key]
                        + (1 - decay) * current_avg[key]
                    )
            else:
                logger.info("First EMA merge, using SMA")
                merged_state_dict = {}
                for key in checkpoints[0]["model_state_dict"].keys():
                    tensors = [ckpt["model_state_dict"][key] for ckpt in checkpoints]
                    merged_state_dict[key] = torch.stack(tensors).mean(dim=0)

        # Calculate metrics
        avg_loss = np.mean([ckpt["loss"] for ckpt in checkpoints])
        avg_perplexity = np.mean([ckpt["perplexity"] for ckpt in checkpoints])

        merged_checkpoint = {
            "model_state_dict": merged_state_dict,
            "step": step,
            "merge_strategy": strategy,
            "source_losses": [ckpt["loss"] for ckpt in checkpoints],
            "avg_loss": avg_loss,
            "avg_perplexity": avg_perplexity,
            "active_gpus": list(available_gpus),
            "failed_gpus": list(failed_gpus),
            "timestamp": datetime.now().isoformat(),
        }

    # Save merged checkpoint
    merged_path = merged_dir / f"merged_step{step}.pt"
    torch.save(merged_checkpoint, merged_path)

    logger.info(f"✅ Enhanced merge completed!")
    logger.info(f"   Strategy: {merged_checkpoint.get('merge_strategy', 'unknown')}")
    logger.info(f"   Average loss: {merged_checkpoint.get('avg_loss', 'N/A')}")
    logger.info(f"   Available GPUs: {len(available_gpus)}")
    logger.info(f"   Failed GPUs: {len(failed_gpus)}")

    # Log merge metrics to MLflow
    if run and MLFLOW_AVAILABLE:
        try:
            mlflow.log_metrics(
                {
                    "merge_avg_loss": merged_checkpoint.get("avg_loss", 0),
                    "merge_avg_perplexity": merged_checkpoint.get("avg_perplexity", 0),
                    "merge_active_gpus": len(available_gpus),
                    "merge_failed_gpus": len(failed_gpus),
                },
                step=step,
            )
        except Exception as e:
            logger.warning(f"Merge MLflow logging failed: {e}")

    return merged_checkpoint


def main():
    """Enhanced ByteDance PMA main coordinator"""
    logger = logging.getLogger("PMA-Enhanced-Coordinator")

    print("\n" + "=" * 80)
    print("🧠 ByteDance PMA Production Enhanced")
    print("🛡️  Features: Recovery • MLflow • Fault Tolerance • Memory Monitoring")
    print("=" * 80)

    # Configuration
    config = PMAEnhancedConfig()

    # Check GPUs
    if torch.cuda.device_count() < config.pma_config["num_gpus"]:
        logger.error(
            f"Need {config.pma_config['num_gpus']} GPUs, found {torch.cuda.device_count()}"
        )
        return

    # Setup MLflow
    run = setup_mlflow(config, logger)

    # Display configuration
    logger.info("📊 Enhanced Configuration:")
    logger.info(f"   Model: GPT-2 {config.model_config['n_embd']}×{config.model_config['n_layer']}")
    logger.info(
        f"   Parameters: ~{(config.model_config['n_embd'] * config.model_config['n_layer'] * 4) / 1e6:.0f}M"
    )
    logger.info(
        f"   GPUs: {config.pma_config['num_gpus']} × {[torch.cuda.get_device_name(i) for i in range(config.pma_config['num_gpus'])]}"
    )
    logger.info(f"   Total steps: {config.training_config['max_steps']}")
    logger.info(f"   Initial batch size: {config.training_config['batch_size']} per GPU")
    logger.info(f"   Merge strategy: {config.pma_config['merge_strategy']}")
    logger.info(f"   Recovery enabled: {config.recovery_config['enable_auto_recovery']}")
    logger.info(f"   MLflow tracking: {MLFLOW_AVAILABLE}")
    logger.info("=" * 80)

    # Clean checkpoint directory
    checkpoint_dir = Path(config.pma_config["checkpoint_dir"])
    if checkpoint_dir.exists():
        logger.info(f"Cleaning checkpoint directory: {checkpoint_dir}")
        shutil.rmtree(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Setup multiprocessing
    mp.set_start_method("spawn", force=True)

    # Synchronization primitives
    barrier = mp.Barrier(config.pma_config["num_gpus"])
    merge_ready_queue = mp.Queue()
    merge_complete_event = mp.Event()
    shutdown_event = mp.Event()

    # Shared state for failed GPUs
    manager = mp.Manager()
    failed_gpus_set = manager.set()
    active_gpus_set = set(range(config.pma_config["num_gpus"]))

    # Start enhanced training processes
    processes = []
    logger.info("🚀 Starting enhanced independent training on each GPU...")

    for gpu_id in range(config.pma_config["num_gpus"]):
        p = mp.Process(
            target=train_single_gpu_enhanced,
            args=(
                gpu_id,
                config,
                barrier,
                merge_ready_queue,
                merge_complete_event,
                shutdown_event,
                failed_gpus_set,
                run,
            ),
        )
        p.start()
        processes.append(p)
        logger.info(f"Started enhanced training process on GPU {gpu_id}")

    # Enhanced merge coordinator loop
    try:
        merge_count = 0
        ready_gpus = {}
        max_merges = config.training_config["max_steps"] // config.pma_config["merge_frequency"]

        while merge_count < max_merges:
            try:
                # Wait for GPUs to be ready (with timeout)
                gpu_id, step = merge_ready_queue.get(timeout=600)

                if step not in ready_gpus:
                    ready_gpus[step] = []
                ready_gpus[step].append(gpu_id)

                logger.info(f"GPU {gpu_id} ready for enhanced merge at step {step}")

                # Check if enough GPUs are ready for merge
                active_gpus_for_step = active_gpus_set - failed_gpus_set

                if len(ready_gpus[step]) >= len(active_gpus_for_step):
                    # Perform enhanced merge
                    merged = fault_tolerant_merge(
                        config, step, active_gpus_set, failed_gpus_set, logger, run
                    )
                    merge_count += 1

                    # Clear ready list
                    del ready_gpus[step]

                    # Signal merge complete
                    merge_complete_event.set()

                    logger.info(f"Enhanced merge {merge_count} completed for step {step}")

                    # Check if all GPUs have failed
                    if len(failed_gpus_set) >= config.pma_config["num_gpus"]:
                        logger.error("❌ All GPUs have failed - stopping training")
                        shutdown_event.set()
                        break

            except Exception as e:
                logger.error(f"Error in enhanced merge coordinator: {e}")
                continue

    except KeyboardInterrupt:
        logger.info("⚠️ Enhanced training interrupted by user")
        shutdown_event.set()

    except Exception as e:
        logger.error(f"Error in enhanced merge coordinator: {e}")
        shutdown_event.set()

    # Wait for all processes to complete
    logger.info("Waiting for enhanced training processes to complete...")
    for p in processes:
        p.join()

    # Final summary
    logger.info("\n" + "=" * 80)
    logger.info("🎉 Enhanced ByteDance PMA Training Completed!")
    logger.info(f"🛡️  Failed GPUs: {list(failed_gpus_set) if failed_gpus_set else 'None'}")
    logger.info(f"✅ Successful GPUs: {list(active_gpus_set - failed_gpus_set)}")
    logger.info("=" * 80)

    # Final MLflow logging
    if run and MLFLOW_AVAILABLE:
        try:
            mlflow.log_metrics(
                {
                    "total_failed_gpus": len(failed_gpus_set),
                    "total_successful_gpus": len(active_gpus_set - failed_gpus_set),
                    "total_merges_completed": merge_count,
                }
            )

            mlflow.end_run()
            logger.info("✅ MLflow run completed successfully")

        except Exception as e:
            logger.error(f"Failed to complete MLflow run: {e}")

    logger.info("✅ All enhanced components shut down successfully!")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
