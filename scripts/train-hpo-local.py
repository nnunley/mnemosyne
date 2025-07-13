#!/usr/bin/env python3
"""
Local hyperparameter optimization with MLflow tracking
Runs without Ray dependency but still finds best hyperparameters
"""

import itertools
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List

# MLflow
import mlflow
import numpy as np
import torch
import torch.nn as nn

# Load environment
from dotenv import load_dotenv

load_dotenv(".env.cluster")

print("🚀 Local Hyperparameter Optimization with MLflow")
print("=" * 50)

# Configuration
MLFLOW_URI = "http://<gpu-host>:30500"
NUM_TRIALS = 12  # Number of hyperparameter combinations
MAX_EPOCHS = 20  # Quick epochs for HPO
PARALLEL_TRIALS = 3  # Run 3 trials in parallel


# Model definition (same as before)
class DiffusionTransformer(nn.Module):
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config

        self.embedding = nn.Embedding(config["vocab_size"], config["d_model"])
        self.pos_encoding = nn.Parameter(torch.randn(1, config["seq_length"], config["d_model"]))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config["d_model"],
            nhead=config["n_heads"],
            dim_feedforward=config["d_ff"],
            dropout=config["dropout"],
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config["n_layers"])
        self.output = nn.Linear(config["d_model"], config["vocab_size"])

    def forward(self, x):
        x = self.embedding(x) + self.pos_encoding[:, : x.size(1), :]
        x = self.transformer(x)
        return self.output(x)


def sample_hyperparameters():
    """Sample random hyperparameters"""
    return {
        # Model architecture
        "d_model": random.choice([128, 256, 512]),
        "n_heads": random.choice([4, 8]),
        "n_layers": random.choice([2, 4, 6]),
        "d_ff": random.choice([512, 1024, 2048]),
        "dropout": random.uniform(0.1, 0.5),
        # Training hyperparameters
        "learning_rate": 10 ** random.uniform(-5, -2),
        "batch_size": random.choice([16, 32, 64]),
        "weight_decay": 10 ** random.uniform(-5, -2),
        # Fixed parameters
        "vocab_size": 10000,
        "seq_length": 128,
        "max_epochs": MAX_EPOCHS,
    }


def train_with_config(config: Dict[str, Any], trial_id: int) -> Dict[str, Any]:
    """Train model with specific config and return results"""
    print(f"\n🔄 Trial {trial_id} starting with config:")
    print(
        f"   d_model={config['d_model']}, n_heads={config['n_heads']}, "
        f"n_layers={config['n_layers']}, lr={config['learning_rate']:.2e}"
    )

    # Setup MLflow
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("hpo-local")

    with mlflow.start_run(run_name=f"trial_{trial_id}"):
        mlflow.log_params(config)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = DiffusionTransformer(config).to(device)

        num_params = sum(p.numel() for p in model.parameters())
        mlflow.log_param("num_parameters", num_params)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
        )

        criterion = nn.CrossEntropyLoss()

        best_loss = float("inf")
        early_stop_patience = 5
        early_stop_counter = 0

        for epoch in range(config["max_epochs"]):
            # Training
            model.train()
            epoch_loss = 0
            epoch_acc = 0
            num_batches = 50  # Small number for HPO

            for _ in range(num_batches):
                # Generate batch
                inputs = torch.randint(
                    1, config["vocab_size"], (config["batch_size"], config["seq_length"])
                ).to(device)
                targets = torch.randint(
                    1, config["vocab_size"], (config["batch_size"], config["seq_length"])
                ).to(device)

                outputs = model(inputs)
                loss = criterion(outputs.reshape(-1, config["vocab_size"]), targets.reshape(-1))

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                with torch.no_grad():
                    predictions = torch.argmax(outputs, dim=-1)
                    accuracy = (predictions == targets).float().mean()

                epoch_loss += loss.item()
                epoch_acc += accuracy.item()

            # Average metrics
            avg_loss = epoch_loss / num_batches
            avg_acc = epoch_acc / num_batches
            perplexity = np.exp(avg_loss)

            # Log metrics
            mlflow.log_metrics(
                {"loss": avg_loss, "accuracy": avg_acc, "perplexity": perplexity}, step=epoch
            )

            # Early stopping
            if avg_loss < best_loss:
                best_loss = avg_loss
                early_stop_counter = 0
            else:
                early_stop_counter += 1
                if early_stop_counter >= early_stop_patience:
                    print(f"   Early stopping at epoch {epoch}")
                    break

            if epoch % 5 == 0:
                print(f"   Epoch {epoch}: Loss={avg_loss:.4f}, Acc={avg_acc:.3f}")

        # Final results
        results = {
            "trial_id": trial_id,
            "config": config,
            "best_loss": best_loss,
            "final_accuracy": avg_acc,
            "final_perplexity": perplexity,
            "num_parameters": num_params,
            "epochs_trained": epoch + 1,
        }

        mlflow.log_metrics(
            {"best_loss": best_loss, "final_accuracy": avg_acc, "final_perplexity": perplexity}
        )

        return results


def run_production_training(best_config: Dict[str, Any]):
    """Run full production training with best config"""
    print("\n🚀 Starting production training with best config...")

    # Update config for production
    production_config = best_config.copy()
    production_config.update(
        {
            "max_epochs": 50,
            "num_steps_per_epoch": 500,
            "experiment_name": "production-training-best-hpo",
        }
    )

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(production_config["experiment_name"])

    with mlflow.start_run(run_name="production_run"):
        mlflow.log_params(production_config)
        mlflow.log_param("hpo_method", "local_random_search")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = DiffusionTransformer(production_config).to(device)

        # Multi-GPU if available
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
            mlflow.log_param("multi_gpu", True)
            mlflow.log_param("num_gpus", torch.cuda.device_count())

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=production_config["learning_rate"],
            weight_decay=production_config["weight_decay"],
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=production_config["max_epochs"]
        )

        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        print(f"\n📊 Training for {production_config['max_epochs']} epochs...")
        print(f"   Model: {sum(p.numel() for p in model.parameters()):,} parameters")
        print(f"   Device: {device}")

        for epoch in range(production_config["max_epochs"]):
            model.train()
            epoch_loss = 0
            epoch_acc = 0
            epoch_tokens = 0
            start_time = time.time()

            for step in range(production_config["num_steps_per_epoch"]):
                # Generate batch
                inputs = torch.randint(
                    1,
                    production_config["vocab_size"],
                    (production_config["batch_size"], production_config["seq_length"]),
                ).to(device)
                targets = torch.randint(
                    1,
                    production_config["vocab_size"],
                    (production_config["batch_size"], production_config["seq_length"]),
                ).to(device)

                outputs = model(inputs)
                loss = criterion(
                    outputs.reshape(-1, production_config["vocab_size"]), targets.reshape(-1)
                )

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                with torch.no_grad():
                    predictions = torch.argmax(outputs, dim=-1)
                    accuracy = (predictions == targets).float().mean()

                epoch_loss += loss.item()
                epoch_acc += accuracy.item()
                epoch_tokens += inputs.numel()

                if step % 100 == 0 and step > 0:
                    print(
                        f"   Step {step}/{production_config['num_steps_per_epoch']}: "
                        f"Loss={loss.item():.4f}, Acc={accuracy.item():.3f}"
                    )

            # Epoch metrics
            avg_loss = epoch_loss / production_config["num_steps_per_epoch"]
            avg_acc = epoch_acc / production_config["num_steps_per_epoch"]
            perplexity = np.exp(avg_loss)
            epoch_time = time.time() - start_time
            tokens_per_sec = epoch_tokens / epoch_time

            metrics = {
                "loss": avg_loss,
                "accuracy": avg_acc,
                "perplexity": perplexity,
                "tokens_per_second": tokens_per_sec,
                "learning_rate": scheduler.get_last_lr()[0],
            }

            mlflow.log_metrics(metrics, step=epoch)
            scheduler.step()

            print(f"\n📈 Epoch {epoch + 1}/{production_config['max_epochs']}:")
            print(f"   Loss: {avg_loss:.4f}, Perplexity: {perplexity:.2f}")
            print(f"   Accuracy: {avg_acc:.3f}, Tokens/sec: {tokens_per_sec:.0f}")

            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                if hasattr(model, "module"):
                    mlflow.pytorch.log_model(model.module, f"checkpoint_epoch_{epoch+1}")
                else:
                    mlflow.pytorch.log_model(model, f"checkpoint_epoch_{epoch+1}")

        # Save final model
        if hasattr(model, "module"):
            mlflow.pytorch.log_model(model.module, "final_model")
        else:
            mlflow.pytorch.log_model(model, "final_model")

        print(f"\n✅ Production training complete!")
        print(f"📊 Final metrics:")
        print(f"   Loss: {avg_loss:.4f}")
        print(f"   Perplexity: {perplexity:.2f}")
        print(f"   Accuracy: {avg_acc:.3f}")


def main():
    # Generate trial configs
    print(f"🎲 Generating {NUM_TRIALS} hyperparameter configurations...")
    configs = [sample_hyperparameters() for _ in range(NUM_TRIALS)]

    # Run trials in parallel
    print(f"\n🏃 Running {NUM_TRIALS} trials ({PARALLEL_TRIALS} in parallel)...")
    results = []

    with ProcessPoolExecutor(max_workers=PARALLEL_TRIALS) as executor:
        # Submit trials
        future_to_config = {
            executor.submit(train_with_config, config, i): (i, config)
            for i, config in enumerate(configs)
        }

        # Collect results
        for future in as_completed(future_to_config):
            trial_id, config = future_to_config[future]
            try:
                result = future.result()
                results.append(result)
                print(f"✅ Trial {trial_id} complete: Loss={result['best_loss']:.4f}")
            except Exception as e:
                print(f"❌ Trial {trial_id} failed: {e}")

    # Find best config
    best_result = min(results, key=lambda x: x["best_loss"])

    print(f"\n🏆 Best hyperparameters found:")
    print(f"   Trial ID: {best_result['trial_id']}")
    print(f"   Best Loss: {best_result['best_loss']:.4f}")
    print(f"   Config:")
    for key, value in best_result["config"].items():
        if key not in ["vocab_size", "seq_length", "max_epochs"]:
            print(f"     {key}: {value}")

    # Log summary to MLflow
    mlflow.set_experiment("hpo-summary")
    with mlflow.start_run():
        mlflow.log_params(best_result["config"])
        mlflow.log_metrics(
            {
                "best_loss": best_result["best_loss"],
                "best_accuracy": best_result["final_accuracy"],
                "best_perplexity": best_result["final_perplexity"],
                "num_trials": NUM_TRIALS,
            }
        )

    print(f"\n📊 View HPO results at: {MLFLOW_URI}")

    # Queue production training
    print("\n" + "=" * 50)
    run_production_training(best_result["config"])

    print(f"\n🎉 All training complete!")
    print(f"📈 View all results at: {MLFLOW_URI}")


if __name__ == "__main__":
    main()
