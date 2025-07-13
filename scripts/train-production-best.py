#!/usr/bin/env python3
"""
Production training with best hyperparameters from HPO
Automatically finds and uses the best configuration from MLflow
"""

import json
import os
import sys
import time
from datetime import datetime

# MLflow
import mlflow
import numpy as np
import torch
import torch.nn as nn

# Load environment
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

load_dotenv(".env.cluster")

print("🚀 Production Training with Best Hyperparameters")
print("=" * 50)

# Configuration
MLFLOW_URI = "http://<gpu-host>:30500"
HPO_EXPERIMENT_NAME = "hpo-local"
PRODUCTION_EXPERIMENT_NAME = "production-best-config"


# Model definition
class DiffusionTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.embedding = nn.Embedding(config["vocab_size"], config["d_model"])
        self.pos_encoding = nn.Parameter(torch.randn(1, config["seq_length"], config["d_model"]))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config["d_model"],
            nhead=config["n_heads"],
            dim_feedforward=config["d_ff"],
            dropout=config["dropout"],
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config["n_layers"])
        self.layer_norm = nn.LayerNorm(config["d_model"])
        self.output = nn.Linear(config["d_model"], config["vocab_size"])

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        x = self.embedding(x) + self.pos_encoding[:, : x.size(1), :]
        x = self.transformer(x)
        x = self.layer_norm(x)
        return self.output(x)


def find_best_hpo_config():
    """Find the best hyperparameters from HPO experiment"""
    client = MlflowClient(tracking_uri=MLFLOW_URI)

    # Get HPO experiment
    experiments = client.search_experiments()
    hpo_exp = None
    for exp in experiments:
        if exp.name == HPO_EXPERIMENT_NAME:
            hpo_exp = exp
            break

    if not hpo_exp:
        raise ValueError(f"HPO experiment '{HPO_EXPERIMENT_NAME}' not found!")

    # Find best run
    runs = client.search_runs(
        experiment_ids=[hpo_exp.experiment_id], order_by=["metrics.best_loss ASC"], max_results=1
    )

    if not runs:
        raise ValueError("No completed HPO runs found!")

    best_run = runs[0]
    print(f"\n🏆 Found best HPO run: {best_run.info.run_id}")
    print(f"   Best loss: {best_run.data.metrics.get('best_loss', 'N/A'):.4f}")

    # Extract hyperparameters
    params = best_run.data.params
    config = {
        "d_model": int(params.get("d_model", 256)),
        "n_heads": int(params.get("n_heads", 8)),
        "n_layers": int(params.get("n_layers", 4)),
        "d_ff": int(params.get("d_ff", 1024)),
        "dropout": float(params.get("dropout", 0.1)),
        "learning_rate": float(params.get("learning_rate", 1e-4)),
        "batch_size": int(params.get("batch_size", 32)),
        "weight_decay": float(params.get("weight_decay", 0.01)),
        "vocab_size": int(params.get("vocab_size", 10000)),
        "seq_length": int(params.get("seq_length", 128)),
    }

    return config, best_run.info.run_id


def train_production(config, hpo_run_id):
    """Run production training with best config"""

    # Production training configuration
    prod_config = config.copy()
    prod_config.update(
        {
            "num_epochs": 100,  # Full production epochs
            "steps_per_epoch": 1000,
            "warmup_steps": 500,
            "gradient_accumulation": 4,
            "save_every": 10,
            "eval_every": 5,
            "hpo_run_id": hpo_run_id,
        }
    )

    # Setup MLflow
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(PRODUCTION_EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"production_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        # Log all parameters
        mlflow.log_params(prod_config)
        mlflow.set_tag("training_type", "production")
        mlflow.set_tag("based_on_hpo", hpo_run_id)

        # Device setup
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\n🖥️  Using device: {device}")

        # Create model
        model = DiffusionTransformer(prod_config).to(device)

        # Multi-GPU if available
        if torch.cuda.device_count() > 1:
            print(f"🔥 Using {torch.cuda.device_count()} GPUs with DataParallel")
            model = nn.DataParallel(model)

        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        print(f"📊 Model parameters: {num_params:,}")
        mlflow.log_param("num_parameters", num_params)

        # Optimizer and scheduler
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=prod_config["learning_rate"],
            weight_decay=prod_config["weight_decay"],
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        total_steps = prod_config["num_epochs"] * prod_config["steps_per_epoch"]
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=prod_config["warmup_steps"], T_mult=2
        )

        # Loss function with label smoothing
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        # Training metrics
        best_loss = float("inf")
        training_start = time.time()

        print(f"\n🏃 Starting production training...")
        print(f"   Epochs: {prod_config['num_epochs']}")
        print(f"   Steps per epoch: {prod_config['steps_per_epoch']}")
        print(f"   Total steps: {total_steps}")
        print(f"   Gradient accumulation: {prod_config['gradient_accumulation']}")

        # Training loop
        for epoch in range(prod_config["num_epochs"]):
            epoch_start = time.time()
            model.train()

            epoch_loss = 0
            epoch_acc = 0
            epoch_tokens = 0

            # Progress bar
            print(f"\n📈 Epoch {epoch + 1}/{prod_config['num_epochs']}")

            for step in range(prod_config["steps_per_epoch"]):
                # Generate synthetic batch (replace with real data)
                inputs = torch.randint(
                    1,
                    prod_config["vocab_size"],
                    (prod_config["batch_size"], prod_config["seq_length"]),
                ).to(device)
                targets = torch.randint(
                    1,
                    prod_config["vocab_size"],
                    (prod_config["batch_size"], prod_config["seq_length"]),
                ).to(device)

                # Forward pass
                outputs = model(inputs)
                loss = criterion(
                    outputs.reshape(-1, prod_config["vocab_size"]), targets.reshape(-1)
                )
                loss = loss / prod_config["gradient_accumulation"]

                # Backward pass
                loss.backward()

                # Gradient accumulation
                if (step + 1) % prod_config["gradient_accumulation"] == 0:
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                    # Optimizer step
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                # Metrics
                with torch.no_grad():
                    predictions = torch.argmax(outputs, dim=-1)
                    accuracy = (predictions == targets).float().mean()

                    epoch_loss += loss.item() * prod_config["gradient_accumulation"]
                    epoch_acc += accuracy.item()
                    epoch_tokens += inputs.numel()

                # Progress logging
                if step % 100 == 0 and step > 0:
                    avg_loss = epoch_loss / (step + 1)
                    avg_acc = epoch_acc / (step + 1)
                    tokens_per_sec = epoch_tokens / (time.time() - epoch_start)

                    print(
                        f"   Step {step}/{prod_config['steps_per_epoch']} | "
                        f"Loss: {avg_loss:.4f} | Acc: {avg_acc:.3f} | "
                        f"Tokens/sec: {tokens_per_sec:.0f}"
                    )

                    # Log to MLflow
                    global_step = epoch * prod_config["steps_per_epoch"] + step
                    mlflow.log_metrics(
                        {
                            "train_loss": avg_loss,
                            "train_accuracy": avg_acc,
                            "learning_rate": scheduler.get_last_lr()[0],
                            "tokens_per_second": tokens_per_sec,
                        },
                        step=global_step,
                    )

            # Epoch summary
            epoch_time = time.time() - epoch_start
            avg_loss = epoch_loss / prod_config["steps_per_epoch"]
            avg_acc = epoch_acc / prod_config["steps_per_epoch"]
            perplexity = np.exp(avg_loss)

            print(f"\n✅ Epoch {epoch + 1} complete:")
            print(f"   Loss: {avg_loss:.4f} | Perplexity: {perplexity:.2f}")
            print(f"   Accuracy: {avg_acc:.3f} | Time: {epoch_time:.1f}s")

            # Log epoch metrics
            mlflow.log_metrics(
                {
                    "epoch_loss": avg_loss,
                    "epoch_accuracy": avg_acc,
                    "epoch_perplexity": perplexity,
                    "epoch_time": epoch_time,
                },
                step=epoch,
            )

            # Save best model
            if avg_loss < best_loss:
                best_loss = avg_loss
                if hasattr(model, "module"):
                    mlflow.pytorch.log_model(model.module, "best_model")
                else:
                    mlflow.pytorch.log_model(model, "best_model")
                print(f"   💾 New best model saved! (loss: {best_loss:.4f})")

            # Periodic checkpoint
            if (epoch + 1) % prod_config["save_every"] == 0:
                if hasattr(model, "module"):
                    mlflow.pytorch.log_model(model.module, f"checkpoint_epoch_{epoch+1}")
                else:
                    mlflow.pytorch.log_model(model, f"checkpoint_epoch_{epoch+1}")

        # Training complete
        total_time = time.time() - training_start
        print(f"\n🎉 Production training complete!")
        print(f"📊 Final results:")
        print(f"   Best loss: {best_loss:.4f}")
        print(f"   Best perplexity: {np.exp(best_loss):.2f}")
        print(f"   Total time: {total_time/3600:.1f} hours")

        # Log final metrics
        mlflow.log_metrics(
            {
                "best_loss": best_loss,
                "best_perplexity": np.exp(best_loss),
                "total_training_time_hours": total_time / 3600,
            }
        )

        # Save final model
        if hasattr(model, "module"):
            mlflow.pytorch.log_model(model.module, "final_model")
        else:
            mlflow.pytorch.log_model(model, "final_model")

        print(f"\n📈 View results at: {MLFLOW_URI}")
        print(f"   Run ID: {mlflow.active_run().info.run_id}")


def main():
    try:
        # Find best hyperparameters
        print("🔍 Finding best hyperparameters from HPO...")
        best_config, hpo_run_id = find_best_hpo_config()

        print("\n📊 Best configuration found:")
        for key, value in best_config.items():
            print(f"   {key}: {value}")

        # Run production training
        print("\n" + "=" * 50)
        train_production(best_config, hpo_run_id)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Make sure HPO has completed at least one trial!")
        print("   You can also run train-distributed.py with default parameters.")


if __name__ == "__main__":
    main()
