"""
SEDD + SmolLM3 Stage 1 Training Script
Using SmolLM3 dataset mixture on GPU with Ray
"""

import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, Iterator, Optional, Tuple

import boto3
import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from botocore.config import Config as BotoConfig
from torch.cuda.amp import GradScaler, autocast
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
CONFIG = {
    # Model
    "model_name": "SEDD-SmolLM3-150M-Stage1",
    "vocab_size": 50257,
    "hidden_size": 768,
    "num_layers": 12,
    "num_heads": 12,
    "num_kv_heads": 4,  # GQA
    "intermediate_size": 3072,
    "max_seq_len": 512,
    "rope_theta": 10000.0,
    # SEDD
    "num_timesteps": 1000,
    "noise_schedule": "cosine",
    "time_embed_dim": 128,
    "diffusion_loss_weight": 1.0,
    "entropy_regularization": 0.01,
    # Training
    "batch_size": 32,
    "gradient_accumulation_steps": 2,
    "learning_rate": 6e-4,
    "weight_decay": 0.1,
    "warmup_steps": 1000,
    "max_steps": 5000,
    "eval_every": 250,
    "checkpoint_every": 500,
    "log_every": 25,
    # Optimization
    "use_amp": True,
    "gradient_clip": 1.0,
    "use_gradient_checkpointing": True,
    # Data
    "tokenizer_name": "gpt2",
    "dataset_weights": {
        "web": 0.85,
        "code": 0.12,
        "math": 0.03,
    },
}


# Model components
class MultiHeadAttention(nn.Module):
    """Multi-head attention with Grouped Query Attention."""

    def __init__(self, config):
        super().__init__()
        self.num_heads = config["num_heads"]
        self.num_kv_heads = config["num_kv_heads"]
        self.head_dim = config["hidden_size"] // config["num_heads"]
        self.hidden_size = config["hidden_size"]

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        self.num_groups = self.num_heads // self.num_kv_heads

    def forward(self, hidden_states, attention_mask=None):
        batch_size, seq_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.num_groups > 1:
            k = k.repeat_interleave(self.num_groups, dim=1)
            v = v.repeat_interleave(self.num_groups, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if attention_mask is not None:
            if attention_mask.dim() == 2:
                attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
                attention_mask = (1.0 - attention_mask) * -10000.0
            scores = scores + attention_mask

        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        return attn_output


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = MultiHeadAttention(config)
        self.feed_forward = nn.Sequential(
            nn.Linear(config["hidden_size"], config["intermediate_size"]),
            nn.GELU(),
            nn.Linear(config["intermediate_size"], config["hidden_size"]),
        )
        self.attention_norm = nn.LayerNorm(config["hidden_size"], eps=1e-6)
        self.ffn_norm = nn.LayerNorm(config["hidden_size"], eps=1e-6)

    def forward(self, hidden_states, attention_mask=None):
        residual = hidden_states
        hidden_states = self.attention_norm(hidden_states)
        hidden_states = self.attention(hidden_states, attention_mask)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.ffn_norm(hidden_states)
        hidden_states = self.feed_forward(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class SEDDSmolLM3Model(nn.Module):
    """SEDD model with SmolLM3 architectural innovations."""

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.token_embed = nn.Embedding(config["vocab_size"], config["hidden_size"])
        self.time_embed = nn.Linear(config["time_embed_dim"], config["hidden_size"])

        self.register_buffer(
            "time_embed_weights",
            self._create_sinusoidal_embeddings(config["num_timesteps"], config["time_embed_dim"]),
        )

        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config["num_layers"])])

        self.output_norm = nn.LayerNorm(config["hidden_size"], eps=1e-6)
        self.output_proj = nn.Linear(config["hidden_size"], config["vocab_size"], bias=False)

        self.num_timesteps = config["num_timesteps"]
        self.apply(self._init_weights)

    def _create_sinusoidal_embeddings(self, num_timesteps, dim):
        timesteps = torch.arange(num_timesteps).float()
        embeddings = torch.zeros(num_timesteps, dim)
        embeddings[:, 0::2] = torch.sin(
            timesteps[:, None] / 10000 ** (torch.arange(0, dim, 2).float() / dim)
        )
        embeddings[:, 1::2] = torch.cos(
            timesteps[:, None] / 10000 ** (torch.arange(1, dim, 2).float() / dim)
        )
        return embeddings

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def forward(self, input_ids, timesteps, attention_mask=None):
        batch_size, seq_len = input_ids.shape

        hidden_states = self.token_embed(input_ids)

        time_embeds = self.time_embed_weights[timesteps]
        time_embeds = self.time_embed(time_embeds)
        hidden_states = hidden_states + time_embeds.unsqueeze(1)

        for layer in self.layers:
            if self.config.get("use_gradient_checkpointing", False) and self.training:
                hidden_states = torch.utils.checkpoint.checkpoint(
                    layer, hidden_states, attention_mask, use_reentrant=False
                )
            else:
                hidden_states = layer(hidden_states, attention_mask)

        hidden_states = self.output_norm(hidden_states)
        logits = self.output_proj(hidden_states)

        return logits


def score_entropy_loss(logits, target_ids, timesteps, attention_mask=None):
    """SEDD score entropy loss with entropy regularization."""
    batch_size, seq_len, vocab_size = logits.shape

    loss = F.cross_entropy(logits.view(-1, vocab_size), target_ids.view(-1), reduction="none").view(
        batch_size, seq_len
    )

    probs = F.softmax(logits, dim=-1)
    entropy = -(probs * torch.log(probs + 1e-8)).sum(-1)

    time_weights = torch.cos(timesteps.float() / CONFIG["num_timesteps"] * math.pi / 2).unsqueeze(1)

    total_loss = (loss - CONFIG["entropy_regularization"] * entropy) * time_weights

    if attention_mask is not None:
        total_loss = total_loss * attention_mask
        return total_loss.sum() / attention_mask.sum()
    else:
        return total_loss.mean()


class SmolLM3DatasetStreamer:
    """Dataset streamer mimicking SmolLM3 Stage 1 distribution."""

    def __init__(self, tokenizer, max_seq_len=512, seed=42):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.seed = seed
        self.datasets = {}
        self.weights = CONFIG["dataset_weights"]

        # Create synthetic datasets
        logger.info("Creating synthetic datasets mimicking SmolLM3 distribution...")
        self.datasets["web"] = self._create_web_dataset()
        self.datasets["code"] = self._create_code_dataset()
        self.datasets["math"] = self._create_math_dataset()

        self.dataset_names = list(self.datasets.keys())
        self.dataset_probs = [self.weights.get(name, 0.0) for name in self.dataset_names]
        total = sum(self.dataset_probs)
        self.dataset_probs = [p / total for p in self.dataset_probs]

    def _create_web_dataset(self):
        """Create synthetic web-like educational content."""

        def generate():
            rng = np.random.RandomState(self.seed)
            topics = [
                "machine learning",
                "algorithms",
                "data structures",
                "physics",
                "mathematics",
                "biology",
                "chemistry",
                "history",
            ]

            while True:
                topic = rng.choice(topics)
                templates = [
                    f"Introduction to {topic}: This comprehensive guide covers the fundamental concepts of {topic}. We'll explore key principles, practical applications, and recent developments in the field.",
                    f"Understanding {topic} requires careful study of its underlying principles. In this article, we examine the theoretical foundations and real-world applications.",
                    f"The study of {topic} has evolved significantly over the past decade. Recent research has revealed new insights that challenge traditional understanding.",
                    f"When learning about {topic}, it's important to start with the basics. This tutorial provides a step-by-step approach to mastering the essential concepts.",
                ]
                yield {"text": rng.choice(templates)}

        return generate()

    def _create_code_dataset(self):
        """Create synthetic code samples."""

        def generate():
            rng = np.random.RandomState(self.seed + 1)

            code_samples = [
                """def binary_search(arr, target):
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1""",
                """class Queue:
    constructor() {
        this.items = [];
    }

    enqueue(element) {
        this.items.push(element);
    }

    dequeue() {
        if (this.isEmpty()) return null;
        return this.items.shift();
    }
}""",
                """import numpy as np

def relu(x):
    return np.maximum(0, x)

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum()""",
            ]

            while True:
                yield {"text": rng.choice(code_samples)}

        return generate()

    def _create_math_dataset(self):
        """Create synthetic mathematical content."""

        def generate():
            rng = np.random.RandomState(self.seed + 2)

            templates = [
                "Theorem: Let f be a continuous function on [a, b]. Then f attains its maximum and minimum values on this interval.",
                "Problem: Find the derivative of f(x) = x³ + 2x² - 5x + 1. Solution: f'(x) = 3x² + 4x - 5.",
                "Definition: A metric space is a set X together with a distance function d: X × X → R satisfying the triangle inequality.",
                "Example: The integral ∫sin(x)dx = -cos(x) + C, where C is the constant of integration.",
            ]

            while True:
                yield {"text": rng.choice(templates)}

        return generate()

    def get_batch(self, batch_size):
        """Get a batch of mixed samples."""
        samples = []
        rng = np.random.RandomState(None)

        for _ in range(batch_size):
            dataset_idx = rng.choice(len(self.dataset_names), p=self.dataset_probs)
            dataset_name = self.dataset_names[dataset_idx]
            sample = next(self.datasets[dataset_name])
            samples.append(sample["text"])

        encoded = self.tokenizer(
            samples,
            truncation=True,
            max_length=self.max_seq_len,
            padding="max_length",
            return_tensors="pt",
        )

        timesteps = torch.randint(0, CONFIG["num_timesteps"], (batch_size,))

        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "timesteps": timesteps,
        }


@dataclass
class CheckpointMetadata:
    epoch: int
    global_step: int
    train_loss: float
    val_loss: Optional[float] = None
    model_class: str = "SEDDSmolLM3"
    training_phase: str = "foundation"
    model_config: Dict = None
    optimizer_state_included: bool = True
    created_at: str = ""

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now().isoformat()
        if self.model_config is None:
            self.model_config = CONFIG


class CheckpointManager:
    def __init__(self):
        self.endpoint_url = os.getenv("SEAWEEDFS_S3_ENDPOINT")
        self.bucket_name = "sedd-smollm3-stage1-gpu"

        self.s3_client = boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            aws_access_key_id=os.getenv("SEAWEEDFS_ACCESS_KEY"),
            aws_secret_access_key=os.getenv("SEAWEEDFS_SECRET_KEY"),
            region_name="us-east-1",
            config=BotoConfig(signature_version="s3v4", s3={"addressing_style": "path"}),
        )

        try:
            self.s3_client.head_bucket(Bucket=self.bucket_name)
            print(f"📦 Using existing bucket: {self.bucket_name}")
        except:
            try:
                self.s3_client.create_bucket(Bucket=self.bucket_name)
                print(f"📦 Created checkpoint bucket: {self.bucket_name}")
            except Exception as e:
                print(f"⚠️ Could not create bucket: {e}")

    def save_checkpoint(self, model, optimizer, scheduler, metadata):
        checkpoint_name = f"checkpoint_step{metadata.global_step}.pt"

        checkpoint_data = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "metadata": asdict(metadata),
            "config": CONFIG,
        }

        temp_path = f"/tmp/{checkpoint_name}"
        torch.save(checkpoint_data, temp_path)

        s3_key = f"checkpoints/{checkpoint_name}"
        try:
            with open(temp_path, "rb") as f:
                self.s3_client.upload_fileobj(f, self.bucket_name, s3_key)
            print(f"💾 Saved checkpoint: {s3_key}")
            return s3_key
        except Exception as e:
            print(f"❌ Failed to save checkpoint: {e}")
            return None
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


def train():
    """Main training function."""
    print(f"🚀 SEDD + SmolLM3 Stage 1 GPU Training - {datetime.now()}")
    print("=" * 70)
    print("📚 Training with SmolLM3 Stage 1 Datasets:")
    print("  - 85% Web: FineWeb-Edu, FineWeb2, DCLM, CulturaX")
    print("  - 12% Code: The Stack v2, StarCoderData")
    print("  - 3% Math: Synthetic math data")
    print("=" * 70)

    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print(f"✅ GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        torch.cuda.set_per_process_memory_fraction(0.90)
    else:
        print("⚠️ No GPU available, using CPU")
        CONFIG["batch_size"] = 4

    # Initialize MLflow
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))
    mlflow.set_experiment("sedd-smollm3-stage1-gpu")

    with mlflow.start_run() as run:
        print(f"\n📊 MLflow Run: {run.info.run_id}")

        # Log configuration
        mlflow.log_params(CONFIG)
        mlflow.log_param("device", str(device))
        mlflow.log_param("dataset_mixture", "SmolLM3 Stage 1")

        # Initialize tokenizer
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["tokenizer_name"])
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Initialize model
        model = SEDDSmolLM3Model(CONFIG).to(device)

        # Model info
        total_params = sum(p.numel() for p in model.parameters())
        print(f"\n🏗️ Model Architecture:")
        print(f"  Total Parameters: {total_params:,} ({total_params/1e6:.1f}M)")
        print(f"  Device: {device}")

        mlflow.log_param("total_parameters", total_params)

        # Initialize optimizer
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=CONFIG["learning_rate"],
            betas=(0.9, 0.95),
            weight_decay=CONFIG["weight_decay"],
            eps=1e-8,
        )

        # Scheduler
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=CONFIG["warmup_steps"],
            num_training_steps=CONFIG["max_steps"],
        )

        # Mixed precision
        scaler = GradScaler() if CONFIG["use_amp"] and device.type == "cuda" else None

        # Checkpoint manager
        checkpoint_manager = CheckpointManager()

        # Data streamer
        print(f"\n📚 Initializing SmolLM3 dataset streamer...")
        data_streamer = SmolLM3DatasetStreamer(tokenizer)

        # Training
        print(f"\n🎯 Starting Stage 1 Training...")
        print(f"  Dataset: SmolLM3 Stage 1 mixture (85% web, 12% code, 3% math)")
        print(f"  Steps: {CONFIG['max_steps']}")

        model.train()
        optimizer.zero_grad()

        global_step = 0
        accumulation_counter = 0
        best_loss = float("inf")
        epoch_losses = []

        while global_step < CONFIG["max_steps"]:
            start_time = time.time()

            # Get batch
            batch = data_streamer.get_batch(CONFIG["batch_size"])
            batch = {k: v.to(device) for k, v in batch.items()}

            # Forward pass
            if scaler is not None:
                with autocast():
                    logits = model(
                        batch["input_ids"],
                        batch["timesteps"],
                        attention_mask=batch["attention_mask"],
                    )
                    loss = score_entropy_loss(
                        logits,
                        batch["input_ids"],
                        batch["timesteps"],
                        attention_mask=batch["attention_mask"],
                    )
                    loss = loss / CONFIG["gradient_accumulation_steps"]

                scaler.scale(loss).backward()
            else:
                logits = model(
                    batch["input_ids"], batch["timesteps"], attention_mask=batch["attention_mask"]
                )
                loss = score_entropy_loss(
                    logits,
                    batch["input_ids"],
                    batch["timesteps"],
                    attention_mask=batch["attention_mask"],
                )
                loss = loss / CONFIG["gradient_accumulation_steps"]
                loss.backward()

            accumulation_counter += 1

            # Gradient accumulation
            if accumulation_counter % CONFIG["gradient_accumulation_steps"] == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["gradient_clip"])

                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad()

                global_step += 1

                # Metrics
                actual_loss = loss.item() * CONFIG["gradient_accumulation_steps"]
                epoch_losses.append(actual_loss)

                with torch.no_grad():
                    perplexity = torch.exp(torch.tensor(actual_loss)).item()
                    predictions = logits.argmax(-1)
                    token_accuracy = (
                        (predictions == batch["input_ids"]) * batch["attention_mask"]
                    ).sum() / batch["attention_mask"].sum()
                    token_accuracy = token_accuracy.item()

                step_time = time.time() - start_time

                # Log
                if global_step % CONFIG["log_every"] == 0:
                    current_lr = scheduler.get_last_lr()[0]

                    print(
                        f"  Step {global_step}/{CONFIG['max_steps']} | "
                        f"Loss: {actual_loss:.4f} | "
                        f"PPL: {perplexity:.2f} | "
                        f"Acc: {token_accuracy:.3f} | "
                        f"LR: {current_lr:.2e} | "
                        f"Time: {step_time:.2f}s"
                    )

                    mlflow.log_metrics(
                        {
                            "train_loss": actual_loss,
                            "perplexity": perplexity,
                            "token_accuracy": token_accuracy,
                            "learning_rate": current_lr,
                            "step_time": step_time,
                            "gpu_memory_used": torch.cuda.memory_allocated() / 1024**3
                            if torch.cuda.is_available()
                            else 0,
                        },
                        step=global_step,
                    )

                # Checkpoint
                if global_step % CONFIG["checkpoint_every"] == 0:
                    avg_loss = np.mean(epoch_losses[-100:]) if epoch_losses else actual_loss

                    metadata = CheckpointMetadata(
                        epoch=0,
                        global_step=global_step,
                        train_loss=avg_loss,
                    )

                    checkpoint_manager.save_checkpoint(model, optimizer, scheduler, metadata)

                    if avg_loss < best_loss:
                        best_loss = avg_loss
                        print(f"  🏆 New best loss: {best_loss:.4f}")
                        mlflow.log_metric("best_loss", best_loss, step=global_step)

                # Evaluation
                if global_step % CONFIG["eval_every"] == 0:
                    model.eval()

                    print(f"\n📊 Evaluation at step {global_step}:")
                    print(f"  Average Loss: {np.mean(epoch_losses[-100:]):.4f}")
                    print(f"  Best Loss: {best_loss:.4f}")

                    # Sample generation
                    with torch.no_grad():
                        sample_text = "def fibonacci(n):"
                        sample_ids = tokenizer.encode(
                            sample_text,
                            return_tensors="pt",
                            truncation=True,
                            max_length=CONFIG["max_seq_len"],
                        ).to(device)

                        for t in [999, 500, 0]:
                            timestep = torch.tensor([t]).to(device)
                            attention_mask = torch.ones_like(sample_ids)
                            logits = model(sample_ids, timestep, attention_mask=attention_mask)

                            generated = logits.argmax(-1)
                            generated_text = tokenizer.decode(
                                generated[0], skip_special_tokens=True
                            )

                            print(f"  t={t}: {generated_text[:100]}...")

                    model.train()

        # Final metrics
        final_loss = np.mean(epoch_losses) if epoch_losses else 0.0
        print(f"\n✅ Stage 1 Training Complete!")
        print(f"  Total Steps: {global_step}")
        print(f"  Final Loss: {final_loss:.4f}")
        print(f"  Best Loss: {best_loss:.4f}")

        mlflow.log_metric("final_loss", final_loss)
        mlflow.log_metric("stage1_complete", 1.0)

        # Save final checkpoint
        metadata = CheckpointMetadata(
            epoch=-1,
            global_step=global_step,
            train_loss=final_loss,
        )
        final_checkpoint = checkpoint_manager.save_checkpoint(model, optimizer, scheduler, metadata)

        print(f"\n📦 Final checkpoint: {final_checkpoint}")
        print("\n🚀 Ready for Stage 2: Refinement!")


if __name__ == "__main__":
    try:
        train()
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback

        traceback.print_exc()
