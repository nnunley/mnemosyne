#!/usr/bin/env python3
"""
SEDD Stage 1 Training Script for Ray Distributed Computing
"""

import os
import sys
import ray
import torch
import torch.nn as nn
import mlflow
from datetime import datetime

def main():
    print("Starting SEDD Stage 1 Training with Ray")
    print("Date:", datetime.now())
    
    # Check Ray cluster connection
    print("Ray Cluster Resources:", ray.cluster_resources())
    
    # Check GPU availability
    print("CUDA Available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU Count:", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    
    # Setup MLflow
    os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow-server.mlflow.svc.cluster.local:5000"
    mlflow.set_experiment("sedd-stage1-rayjob")
    
    @ray.remote(num_gpus=1)
    class SEDDTrainer:
        def __init__(self):
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"Trainer initialized on device: {self.device}")
            
            # Simple SEDD-inspired model
            self.model = self._create_model()
            self.model.to(self.device)
            
            total_params = sum(p.numel() for p in self.model.parameters())
            print(f"Model parameters: {total_params:,}")
        
        def _create_model(self):
            class SimpleSEDD(nn.Module):
                def __init__(self, vocab_size=50257, hidden_size=768, num_layers=2):
                    super().__init__()
                    self.embedding = nn.Embedding(vocab_size, hidden_size)
                    self.transformer = nn.TransformerEncoder(
                        nn.TransformerEncoderLayer(
                            hidden_size, 
                            nhead=8, 
                            batch_first=True,
                            dropout=0.1
                        ),
                        num_layers=num_layers
                    )
                    self.output = nn.Linear(hidden_size, vocab_size)
                    self.dropout = nn.Dropout(0.1)
                
                def forward(self, x):
                    x = self.embedding(x)
                    x = self.dropout(x)
                    x = self.transformer(x)
                    return self.output(x)
            
            return SimpleSEDD()
        
        def train_step(self, step):
            self.model.train()
            
            # Create dummy batch (in real training, this would come from dataloader)
            batch_size, seq_len = 8, 256
            input_ids = torch.randint(0, 50257, (batch_size, seq_len)).to(self.device)
            
            # Forward pass
            with torch.cuda.amp.autocast() if self.device.type == "cuda" else torch.no_grad():
                output = self.model(input_ids)
                # Simple next-token prediction loss
                targets = input_ids[:, 1:].contiguous()
                logits = output[:, :-1, :].contiguous()
                loss = nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)), 
                    targets.view(-1)
                )
            
            # Calculate perplexity
            perplexity = torch.exp(loss).item()
            
            return {
                "step": step,
                "loss": loss.item(),
                "perplexity": perplexity,
                "device": str(self.device)
            }
    
    # Create distributed trainer
    trainer = SEDDTrainer.remote()
    
    # Training configuration
    max_steps = 100
    log_every = 10
    
    print(f"Starting distributed training for {max_steps} steps...")
    
    # Start MLflow run
    with mlflow.start_run():
        # Log configuration
        mlflow.log_params({
            "model_type": "simple_sedd_distributed",
            "vocab_size": 50257,
            "hidden_size": 768,
            "num_layers": 2,
            "max_steps": max_steps,
            "batch_size": 8,
            "seq_len": 256,
            "execution": "ray_distributed"
        })
        
        # Training loop
        for step in range(max_steps):
            # Run training step on Ray worker
            metrics = ray.get(trainer.train_step.remote(step))
            
            # Log progress
            if step % log_every == 0:
                print(f"Step {step}: loss={metrics['loss']:.4f}, "
                      f"perplexity={metrics['perplexity']:.2f}, "
                      f"device={metrics['device']}")
                
                # Log to MLflow
                mlflow.log_metrics({
                    "loss": metrics["loss"],
                    "perplexity": metrics["perplexity"]
                }, step=step)
        
        # Final metrics
        final_metrics = ray.get(trainer.train_step.remote(max_steps))
        mlflow.log_metrics({
            "final_loss": final_metrics["loss"],
            "final_perplexity": final_metrics["perplexity"],
            "total_steps": max_steps
        })
        
        print("Distributed training completed successfully!")
        print(f"Final loss: {final_metrics['loss']:.4f}")
        print(f"Final perplexity: {final_metrics['perplexity']:.2f}")
        print("View results at: http://<gpu-host>:30500")

if __name__ == "__main__":
    main()