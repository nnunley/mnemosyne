#!/usr/bin/env python3
"""
Production training script to run on Ray cluster
"""
import os
from datetime import datetime

import mlflow
import numpy as np
import torch
import torch.nn as nn

# Configuration
MLFLOW_URI = "http://mlflow-service.ray-cluster.svc.cluster.local:5000"
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("ray-production-training")

# Best config from optimization
BEST_CONFIG = {
    "d_model": 512,
    "n_heads": 8,
    "n_layers": 6,
    "d_ff": 2048,
    "dropout": 0.1,
    "learning_rate": 5e-4,
    "batch_size": 64,
    "weight_decay": 0.01,
    "vocab_size": 50257,
    "seq_length": 256,
    "num_epochs": 20,  # Reduced for cluster testing
    "steps_per_epoch": 100,
}


class DiffusionTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config["vocab_size"], config["d_model"])
        self.position_embedding = nn.Embedding(config["seq_length"], config["d_model"])
        self.dropout = nn.Dropout(config["dropout"])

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
        self.ln_f = nn.LayerNorm(config["d_model"])
        self.lm_head = nn.Linear(config["d_model"], config["vocab_size"], bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids):
        seq_len = input_ids.size(1)
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)

        x = self.token_embedding(input_ids) + self.position_embedding(pos_ids)
        x = self.dropout(x)
        x = self.transformer(x)
        x = self.ln_f(x)
        return self.lm_head(x)


def train():
    print("🚀 Starting Ray cluster production training")

    # Create run name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"ray_prod_{timestamp}"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(BEST_CONFIG)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {device}")

        model = DiffusionTransformer(BEST_CONFIG).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=BEST_CONFIG["learning_rate"],
            weight_decay=BEST_CONFIG["weight_decay"],
        )
        criterion = nn.CrossEntropyLoss()

        num_params = sum(p.numel() for p in model.parameters())
        print(f"Model parameters: {num_params:,}")
        mlflow.log_param("num_parameters", num_params)

        for epoch in range(BEST_CONFIG["num_epochs"]):
            epoch_loss = 0
            model.train()

            for step in range(BEST_CONFIG["steps_per_epoch"]):
                # Generate batch
                inputs = torch.randint(
                    1,
                    BEST_CONFIG["vocab_size"],
                    (BEST_CONFIG["batch_size"], BEST_CONFIG["seq_length"]),
                    device=device,
                )
                targets = inputs.clone()

                # Forward pass
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(
                    outputs.reshape(-1, BEST_CONFIG["vocab_size"]), targets.reshape(-1)
                )

                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += loss.item()

                if step % 20 == 0:
                    print(
                        f"Epoch {epoch+1}/{BEST_CONFIG['num_epochs']}, Step {step}/{BEST_CONFIG['steps_per_epoch']}, Loss: {loss.item():.4f}"
                    )

            avg_loss = epoch_loss / BEST_CONFIG["steps_per_epoch"]
            perplexity = np.exp(avg_loss)

            mlflow.log_metrics({"epoch_loss": avg_loss, "perplexity": perplexity}, step=epoch)

            print(
                f"Epoch {epoch+1} complete. Avg Loss: {avg_loss:.4f}, Perplexity: {perplexity:.2f}"
            )

        print("✅ Training complete!")
        mlflow.pytorch.log_model(model, "model")


if __name__ == "__main__":
    train()
