#!/usr/bin/env python3
"""
Local hyperparameter optimization without Ray cluster
Uses simple grid search with MLflow tracking
"""

import os
from datetime import datetime
from itertools import product

import mlflow
import numpy as np
import torch
import torch.nn as nn
from dotenv import load_dotenv

# Load environment
load_dotenv(".env.cluster")

# Configuration
MLFLOW_URI = "http://<gpu-host>:30500"

print("🔬 Local Hyperparameter Optimization")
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


def evaluate_config(config):
    """Evaluate a single configuration"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fixed parameters
    full_config = config.copy()
    full_config.update({"vocab_size": 50257, "seq_length": 256})  # GPT-2 vocab

    # Model
    model = DiffusionTransformer(full_config).to(device)

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )

    # Loss
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Quick evaluation (5 epochs, 50 steps each)
    model.train()
    total_loss = 0
    total_acc = 0
    num_steps = 0

    for epoch in range(5):
        for step in range(50):
            # Generate batch
            inputs = torch.randint(
                1,
                full_config["vocab_size"],
                (config["batch_size"], full_config["seq_length"]),
                device=device,
            )
            targets = inputs.clone()
            attention_mask = torch.ones_like(inputs)

            # Forward pass
            optimizer.zero_grad()
            logits = model(inputs, attention_mask)
            loss = criterion(logits.reshape(-1, full_config["vocab_size"]), targets.reshape(-1))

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
                num_steps += 1

    avg_loss = total_loss / num_steps
    avg_acc = total_acc / num_steps
    perplexity = np.exp(avg_loss)

    return {
        "loss": avg_loss,
        "accuracy": avg_acc,
        "perplexity": perplexity,
        "num_parameters": num_params,
    }


def run_hpo():
    """Run hyperparameter optimization"""

    # Setup MLflow
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("local-hpo")

    # Define search space
    search_space = {
        "d_model": [256, 384, 512],
        "n_heads": [4, 6, 8],
        "n_layers": [4, 6],
        "d_ff": [1024, 2048],
        "dropout": [0.1, 0.2],
        "learning_rate": [1e-4, 5e-4],
        "batch_size": [32, 64],
        "weight_decay": [0.01, 0.1],
    }

    # Calculate total combinations
    total_configs = 1
    for values in search_space.values():
        total_configs *= len(values)

    print(f"\n🔍 Search space:")
    for param, values in search_space.items():
        print(f"   {param}: {values}")
    print(f"\n📊 Total configurations: {total_configs}")

    # Results storage
    all_results = []
    best_config = None
    best_loss = float("inf")

    # Grid search
    param_names = list(search_space.keys())
    param_values = [search_space[name] for name in param_names]

    print("\n🚀 Starting hyperparameter search...")

    for i, values in enumerate(product(*param_values)):
        config = dict(zip(param_names, values))

        # Ensure d_ff is a multiple of d_model
        if config["d_ff"] < config["d_model"] * 2:
            config["d_ff"] = config["d_model"] * 4

        # Ensure n_heads divides d_model
        if config["d_model"] % config["n_heads"] != 0:
            continue

        print(f"\n🧪 Trial {i+1}/{total_configs}")
        print(f"   Config: {config}")

        # Run trial with MLflow
        with mlflow.start_run(run_name=f"trial_{i+1}"):
            # Log parameters
            mlflow.log_params(config)

            # Evaluate configuration
            try:
                metrics = evaluate_config(config)

                # Log metrics
                mlflow.log_metrics(metrics)

                # Track results
                result = config.copy()
                result.update(metrics)
                all_results.append(result)

                print(f"   Loss: {metrics['loss']:.4f}")
                print(f"   Accuracy: {metrics['accuracy']:.3f}")
                print(f"   Perplexity: {metrics['perplexity']:.2f}")
                print(f"   Parameters: {metrics['num_parameters']:,}")

                # Update best
                if metrics["loss"] < best_loss:
                    best_loss = metrics["loss"]
                    best_config = config
                    print("   🏆 New best configuration!")

            except Exception as e:
                print(f"   ❌ Trial failed: {e}")
                mlflow.log_metric("failed", 1)

    # Summary
    print("\n" + "=" * 50)
    print("🏁 Hyperparameter optimization complete!")

    if best_config:
        print("\n🏆 Best configuration:")
        for key, value in best_config.items():
            print(f"   {key}: {value}")
        print(f"\n📊 Best metrics:")
        print(f"   Loss: {best_loss:.4f}")
        print(f"   Perplexity: {np.exp(best_loss):.2f}")

        # Save best config
        import json

        with open("best_local_hpo_config.json", "w") as f:
            json.dump(best_config, f, indent=2)
        print(f"\n💾 Best config saved to: best_local_hpo_config.json")

    return best_config, all_results


if __name__ == "__main__":
    best_config, results = run_hpo()
    print("\n✅ Ready for production training with optimized hyperparameters!")
