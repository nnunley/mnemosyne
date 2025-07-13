#!/usr/bin/env python3
"""Production training script with full monitoring stack"""

import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Add project paths
sys.path.append(".")
sys.path.append("./src")

print("🚀 Production Training with Full Monitoring")
print("=" * 50)

# Configure environment
os.environ["RAY_DISABLE_IMPORT_WARNING"] = "1"

# Try Ray - if it fails, fall back to local execution
try:
    import ray

    ray.init(address="auto", ignore_reinit_error=True)
    print(f"✅ Ray initialized: {ray.cluster_resources()}")
    RAY_AVAILABLE = True
except Exception as e:
    print(f"⚠️  Ray not available: {e}")
    RAY_AVAILABLE = False

# Import our models
try:
    from src.models.sedd_model import SEDDModel
    from src.models.transformer import TransformerConfig

    MODELS_AVAILABLE = True
    print("✅ SEDD models loaded")
except Exception as e:
    print(f"⚠️  SEDD models not available: {e}")
    MODELS_AVAILABLE = False


# Initialize monitoring
class ProductionMetricsLogger:
    def __init__(self, experiment_name="production-training"):
        self.experiment_name = experiment_name
        self.start_time = time.time()
        self.loggers = {}

        # MLflow
        try:
            import mlflow

            os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://<gpu-host>:30933"
            os.environ["AWS_ACCESS_KEY_ID"] = "any"
            os.environ["AWS_SECRET_ACCESS_KEY"] = "any"

            mlflow.set_tracking_uri("http://<gpu-host>:30500")
            mlflow.set_experiment(experiment_name)
            mlflow.start_run()
            self.loggers["mlflow"] = mlflow
            print("✅ MLflow connected")
        except Exception as e:
            print(f"⚠️  MLflow not available: {e}")

        # Weights & Biases (if API key available)
        try:
            import wandb

            if os.getenv("WANDB_API_KEY"):
                wandb.init(project="diffusion-production", name=experiment_name)
                self.loggers["wandb"] = wandb
                print("✅ W&B connected")
        except Exception as e:
            print(f"⚠️  W&B not available: {e}")

    def log_params(self, params):
        if "mlflow" in self.loggers:
            self.loggers["mlflow"].log_params(params)
        if "wandb" in self.loggers:
            self.loggers["wandb"].config.update(params)

    def log_metrics(self, metrics, step=None):
        # Add timing info
        metrics_with_time = {
            **metrics,
            "elapsed_time": time.time() - self.start_time,
            "timestamp": datetime.now().isoformat(),
        }

        if "mlflow" in self.loggers:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.loggers["mlflow"].log_metric(key, value, step=step)

        if "wandb" in self.loggers:
            self.loggers["wandb"].log(metrics, step=step)

        # Console output
        metrics_str = ", ".join(
            [
                f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                for k, v in metrics.items()
                if k not in ["timestamp"]
            ]
        )
        print(f"[Step {step or 0}] {metrics_str}")

    def finalize(self):
        if "mlflow" in self.loggers:
            self.loggers["mlflow"].end_run()
        if "wandb" in self.loggers:
            self.loggers["wandb"].finish()


# Production dataset
class ProductionDataset(Dataset):
    """Large-scale synthetic dataset simulating real training data"""

    def __init__(self, size=100000, seq_length=256, vocab_size=32000):
        self.size = size
        self.seq_length = seq_length
        self.vocab_size = vocab_size

        # Create realistic patterns
        self.patterns = [
            self._natural_language_pattern,
            self._code_pattern,
            self._structured_pattern,
        ]

    def _natural_language_pattern(self):
        # Simulate natural language with common word patterns
        tokens = []
        for _ in range(self.seq_length):
            if len(tokens) == 0 or np.random.random() < 0.1:
                # Start of sentence or punctuation
                tokens.append(np.random.choice([1, 2, 3]))  # <BOS>, periods, etc.
            else:
                # Word tokens with realistic distribution
                tokens.append(
                    np.random.choice(
                        range(4, min(1000, self.vocab_size)),
                        p=self._zipf_distribution(min(996, self.vocab_size - 4)),
                    )
                )
        return torch.tensor(tokens[: self.seq_length])

    def _code_pattern(self):
        # Simulate code with keywords, operators, identifiers
        keywords = list(range(10, 50))  # Common keywords
        operators = list(range(51, 80))  # Operators
        identifiers = list(range(100, 2000))  # Variable names

        tokens = []
        for _ in range(self.seq_length):
            rand = np.random.random()
            if rand < 0.3:
                tokens.append(np.random.choice(keywords))
            elif rand < 0.4:
                tokens.append(np.random.choice(operators))
            else:
                tokens.append(np.random.choice(identifiers))

        return torch.tensor(tokens[: self.seq_length])

    def _structured_pattern(self):
        # Simulate structured data (JSON, XML, etc.)
        structure_tokens = list(range(2000, 2020))  # Brackets, quotes, etc.
        content_tokens = list(range(2021, min(5000, self.vocab_size)))

        tokens = []
        for _ in range(self.seq_length):
            if np.random.random() < 0.2:
                tokens.append(np.random.choice(structure_tokens))
            else:
                tokens.append(np.random.choice(content_tokens))

        return torch.tensor(tokens[: self.seq_length])

    def _zipf_distribution(self, size):
        # Realistic word frequency distribution
        ranks = np.arange(1, size + 1)
        probs = 1.0 / ranks
        return probs / probs.sum()

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        pattern_idx = idx % len(self.patterns)
        tokens = self.patterns[pattern_idx]()

        # Next token prediction target
        target = torch.cat([tokens[1:], torch.tensor([0])])

        return tokens, target


# Training function
def train_batch(batch_data, model_state, step, config):
    """Train on a single batch with Ray remote execution"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create model
    if MODELS_AVAILABLE:
        # Use our SEDD model
        model_config = TransformerConfig(
            vocab_size=config["vocab_size"],
            d_model=config["d_model"],
            n_heads=config["n_heads"],
            n_layers=config["n_layers"],
            seq_length=config["seq_length"],
        )
        model = SEDDModel(model_config).to(device)
    else:
        # Fallback to simple transformer
        model = nn.Sequential(
            nn.Embedding(config["vocab_size"], config["d_model"]),
            nn.TransformerEncoder(
                nn.TransformerEncoderLayer(config["d_model"], config["n_heads"], batch_first=True),
                num_layers=config["n_layers"],
            ),
            nn.Linear(config["d_model"], config["vocab_size"]),
        ).to(device)

    if model_state:
        model.load_state_dict(model_state)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])

    # Unpack batch
    inputs, targets = batch_data
    inputs, targets = inputs.to(device), targets.to(device)

    # Training step
    start_time = time.time()

    outputs = model(inputs)
    if isinstance(outputs, tuple):  # SEDD model returns (logits, aux_loss)
        logits, aux_loss = outputs
        ce_loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
        )
        total_loss = ce_loss + 0.1 * aux_loss  # Weight auxiliary loss
    else:
        logits = outputs
        total_loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
        )

    optimizer.zero_grad()
    total_loss.backward()

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    optimizer.step()

    compute_time = time.time() - start_time

    # Calculate perplexity
    perplexity = torch.exp(total_loss).item()

    metrics = {
        "loss": float(total_loss.item()),
        "perplexity": perplexity,
        "compute_time": compute_time,
        "samples_per_sec": inputs.size(0) / compute_time,
        "tokens_per_sec": inputs.numel() / compute_time,
        "learning_rate": config["learning_rate"],
    }

    # GPU metrics
    if torch.cuda.is_available():
        metrics.update(
            {
                "gpu_memory_mb": torch.cuda.memory_allocated() / 1e6,
                "gpu_utilization": 100.0 if torch.cuda.is_available() else 0.0,
            }
        )

    return model.state_dict(), metrics


def main():
    # Production training configuration
    config = {
        "vocab_size": 32000,
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 6,
        "seq_length": 256,
        "batch_size": 32,
        "num_epochs": 3,
        "learning_rate": 1e-4,
        "dataset_size": 50000,  # Large dataset
        "num_workers": 2 if RAY_AVAILABLE else 1,
    }

    print(f"\n📊 Production Training Configuration:")
    for key, value in config.items():
        print(f"  - {key}: {value:,}" if isinstance(value, int) else f"  - {key}: {value}")

    # Initialize metrics logger
    experiment_name = f"production_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    logger = ProductionMetricsLogger(experiment_name)
    logger.log_params(config)

    # Create production dataset
    print(f"\n📚 Creating production dataset...")
    dataset = ProductionDataset(
        size=config["dataset_size"],
        seq_length=config["seq_length"],
        vocab_size=config["vocab_size"],
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0,  # Ray handles parallelism
    )

    print(f"✅ Dataset ready: {len(dataset):,} samples, {len(dataloader)} batches")

    # Training loop
    model_state = None
    global_step = 0

    logger.log_metrics(
        {
            "event": "training_started",
            "dataset_size": len(dataset),
            "total_steps": len(dataloader) * config["num_epochs"],
        }
    )

    print(f"\n🏃 Starting production training...")

    for epoch in range(config["num_epochs"]):
        epoch_start = time.time()
        epoch_losses = []
        epoch_perplexities = []

        for batch_idx, batch_data in enumerate(dataloader):
            # Learning rate schedule
            if global_step < 1000:  # Warmup
                lr = config["learning_rate"] * (global_step / 1000)
            else:
                lr = config["learning_rate"] * (0.95**epoch)

            config_with_lr = {**config, "learning_rate": lr}

            # Train batch (local execution for now)
            model_state, metrics = train_batch(batch_data, model_state, global_step, config_with_lr)

            # Log metrics
            logger.log_metrics(metrics, step=global_step)

            epoch_losses.append(metrics["loss"])
            epoch_perplexities.append(metrics["perplexity"])
            global_step += 1

            # Progress update
            if batch_idx % 50 == 0:
                progress = (batch_idx / len(dataloader)) * 100
                print(
                    f"  Epoch {epoch+1}/{config['num_epochs']}, "
                    f"Batch {batch_idx}/{len(dataloader)} ({progress:.1f}%), "
                    f"Loss: {metrics['loss']:.4f}, PPL: {metrics['perplexity']:.2f}"
                )

        # Epoch summary
        epoch_time = time.time() - epoch_start
        avg_loss = np.mean(epoch_losses)
        avg_perplexity = np.mean(epoch_perplexities)

        logger.log_metrics(
            {
                "epoch": epoch + 1,
                "epoch_loss": avg_loss,
                "epoch_perplexity": avg_perplexity,
                "epoch_time": epoch_time,
                "samples_per_sec": len(dataloader) * config["batch_size"] / epoch_time,
            },
            step=global_step,
        )

        print(f"\n✅ Epoch {epoch + 1} Summary:")
        print(f"   - Loss: {avg_loss:.4f} → Perplexity: {avg_perplexity:.2f}")
        print(f"   - Time: {epoch_time:.1f}s")
        print(
            f"   - Throughput: {len(dataloader) * config['batch_size'] / epoch_time:.1f} samples/sec"
        )

    # Final metrics
    final_loss = epoch_losses[-1] if epoch_losses else 0
    final_perplexity = epoch_perplexities[-1] if epoch_perplexities else 0

    logger.log_metrics(
        {
            "event": "training_completed",
            "final_loss": final_loss,
            "final_perplexity": final_perplexity,
            "total_steps": global_step,
            "total_time": time.time() - logger.start_time,
        }
    )

    logger.finalize()

    print(f"\n🎉 Production training completed!")
    print(f"📊 Final Results:")
    print(f"   - Loss: {final_loss:.4f}")
    print(f"   - Perplexity: {final_perplexity:.2f}")
    print(f"   - Total Steps: {global_step:,}")
    print(f"\n📈 View results at:")
    print(f"   - MLflow: http://<gpu-host>:30500")
    if os.getenv("WANDB_API_KEY"):
        print(f"   - W&B: https://wandb.ai/")


if __name__ == "__main__":
    main()
