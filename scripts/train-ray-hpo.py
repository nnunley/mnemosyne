#!/usr/bin/env python3
"""
Distributed hyperparameter optimization using Ray Tune
Runs on the Ray cluster with Python 3.13.5
"""

import os
import sys

import mlflow
import numpy as np
import ray
import torch
import torch.nn as nn
from dotenv import load_dotenv
from ray import tune
from ray.air import RunConfig, ScalingConfig
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.hyperopt import HyperOptSearch

# Load environment
load_dotenv(".env.cluster")

# Ray cluster connection
RAY_ADDRESS = "ray://<gpu-host>:30005"
MLFLOW_URI = "http://<gpu-host>:30500"

print("🔬 Ray Tune Hyperparameter Optimization")
print("=" * 50)


class DiffusionTransformer(nn.Module):
    """Simplified transformer for HPO"""

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Token and position embeddings
        self.token_embedding = nn.Embedding(config["vocab_size"], config["d_model"])
        self.position_embedding = nn.Embedding(config["seq_length"], config["d_model"])
        self.dropout = nn.Dropout(config["dropout"])

        # Transformer blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config["d_model"],
            nhead=config["n_heads"],
            dim_feedforward=config["d_ff"],
            dropout=config["dropout"],
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config["n_layers"])

        # Output layers
        self.ln_f = nn.LayerNorm(config["d_model"])
        self.lm_head = nn.Linear(config["d_model"], config["vocab_size"], bias=False)

        # Weight tying
        self.lm_head.weight = self.token_embedding.weight

        # Initialize weights
        self.apply(self._init_weights)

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

    def forward(self, input_ids, attention_mask=None):
        batch_size, seq_length = input_ids.shape

        # Create position ids
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        # Embeddings
        token_embeds = self.token_embedding(input_ids)
        position_embeds = self.position_embedding(position_ids)
        hidden_states = self.dropout(token_embeds + position_embeds)

        # Transformer
        if attention_mask is not None:
            attention_mask = attention_mask.float()
            attention_mask = (1.0 - attention_mask) * -10000.0

        hidden_states = self.transformer(hidden_states, src_key_padding_mask=attention_mask)

        # Output
        hidden_states = self.ln_f(hidden_states)
        logits = self.lm_head(hidden_states)

        return logits


def train_epoch(model, optimizer, criterion, config, device):
    """Train for one epoch and return metrics"""
    model.train()
    total_loss = 0
    total_acc = 0
    num_batches = 100  # Quick HPO

    for _ in range(num_batches):
        # Generate batch
        inputs = torch.randint(
            1, config["vocab_size"], (config["batch_size"], config["seq_length"]), device=device
        )
        targets = inputs.clone()
        attention_mask = torch.ones_like(inputs)

        # Forward pass
        optimizer.zero_grad()
        logits = model(inputs, attention_mask)
        loss = criterion(logits.reshape(-1, config["vocab_size"]), targets.reshape(-1))

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Metrics
        with torch.no_grad():
            predictions = torch.argmax(logits, dim=-1)
            accuracy = (predictions == targets).float().mean()
            total_loss += loss.item()
            total_acc += accuracy.item()

    return total_loss / num_batches, total_acc / num_batches


def train_model(config):
    """Training function for Ray Tune"""
    # Setup MLflow
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("ray-tune-hpo")

    with mlflow.start_run():
        # Log hyperparameters
        mlflow.log_params(config)

        # Device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Fixed parameters
        full_config = config.copy()
        full_config.update({"vocab_size": 50257, "seq_length": 256})  # GPT-2 vocab

        # Model
        model = DiffusionTransformer(full_config).to(device)

        # Optimizer
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config.get("weight_decay", 0.01),
        )

        # Loss
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        # Training loop
        best_loss = float("inf")
        for epoch in range(10):  # Quick HPO epochs
            train_loss, train_acc = train_epoch(model, optimizer, criterion, full_config, device)

            # Log to MLflow
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_acc,
                    "train_perplexity": np.exp(train_loss),
                },
                step=epoch,
            )

            # Report to Ray Tune
            ray.train.report(
                {"loss": train_loss, "accuracy": train_acc, "perplexity": np.exp(train_loss)}
            )

            # Track best
            if train_loss < best_loss:
                best_loss = train_loss

        # Log final best
        mlflow.log_metric("best_loss", best_loss)
        mlflow.log_metric("best_perplexity", np.exp(best_loss))


def run_hpo():
    """Run distributed hyperparameter optimization"""

    # Connect to Ray cluster
    print(f"🔌 Connecting to Ray cluster at {RAY_ADDRESS}")
    ray.init(address=RAY_ADDRESS, ignore_reinit_error=True)

    # Verify connection
    print(f"✅ Connected to Ray cluster")
    print(f"   Resources: {ray.available_resources()}")

    # Search space
    search_space = {
        "d_model": tune.choice([256, 384, 512, 768]),
        "n_heads": tune.choice([4, 6, 8, 12]),
        "n_layers": tune.choice([4, 6, 8, 10]),
        "d_ff": tune.sample_from(lambda spec: spec.config.d_model * 4),
        "dropout": tune.uniform(0.0, 0.3),
        "learning_rate": tune.loguniform(1e-5, 1e-3),
        "batch_size": tune.choice([32, 64, 128]),
        "weight_decay": tune.loguniform(1e-4, 1e-1),
    }

    # Scheduler for early stopping
    scheduler = ASHAScheduler(
        metric="loss", mode="min", max_t=10, grace_period=3, reduction_factor=2
    )

    # Search algorithm
    search_alg = HyperOptSearch(metric="loss", mode="min")

    # Run configuration
    run_config = RunConfig(
        name="diffusion-transformer-hpo",
        stop={"training_iteration": 10},
        checkpoint_config=ray.train.CheckpointConfig(num_to_keep=1),
    )

    # Tuner
    tuner = tune.Tuner(
        tune.with_resources(train_model, resources={"cpu": 2, "gpu": 0}),  # Adjust based on cluster
        param_space=search_space,
        tune_config=tune.TuneConfig(
            scheduler=scheduler,
            search_alg=search_alg,
            num_samples=20,  # Number of trials
            max_concurrent_trials=4,
        ),
        run_config=run_config,
    )

    print("\n🚀 Starting distributed HPO...")
    print(f"   Trials: 20")
    print(f"   Max concurrent: 4")
    print(f"   Search algorithm: HyperOpt")
    print(f"   Scheduler: ASHA")

    # Run optimization
    results = tuner.fit()

    # Get best result
    best_result = results.get_best_result(metric="loss", mode="min")

    print("\n🏆 Best hyperparameters found:")
    for key, value in best_result.config.items():
        print(f"   {key}: {value}")

    print(f"\n📊 Best metrics:")
    print(f"   Loss: {best_result.metrics['loss']:.4f}")
    print(f"   Accuracy: {best_result.metrics['accuracy']:.3f}")
    print(f"   Perplexity: {best_result.metrics['perplexity']:.2f}")

    # Save best config
    import json

    best_config_path = "best_hpo_config.json"
    with open(best_config_path, "w") as f:
        json.dump(best_result.config, f, indent=2)
    print(f"\n💾 Best config saved to: {best_config_path}")

    # Disconnect from Ray
    ray.shutdown()

    return best_result.config


if __name__ == "__main__":
    try:
        best_config = run_hpo()
        print("\n✅ HPO complete! Ready for production training.")
        print("   Run: python scripts/train-production-best.py")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
