#!/bin/bash
set -e

echo "🚀 Launching SEDD Training with Environment Variables"
echo "===================================================="

# Source cluster environment
source .env.cluster

echo "📊 Configuration:"
echo "  - Ray Client: ${RAY_CLIENT_URL}"
echo "  - Ray Dashboard: ${RAY_DASHBOARD_URL}"
echo "  - MLflow: ${MLFLOW_UI_EXTERNAL}"
echo ""

# Set Kubernetes context
export KUBECONFIG=~/.kube/k3s-workstation-config

echo "🔍 Step 1: Checking Ray cluster status..."
kubectl get raycluster -A
echo ""

echo "📊 Ray pods:"
kubectl get pods -n default | grep ray
echo ""

echo "📚 Step 2: Creating minimal dataset..."
python3 << 'EOF'
import json
from pathlib import Path
from transformers import GPT2TokenizerFast
import torch

# Initialize tokenizer
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# Create minimal samples
samples = []

# Add some code samples
code_samples = [
    "def hello_world():\n    print('Hello, World!')",
    "function factorial(n) {\n    return n <= 1 ? 1 : n * factorial(n - 1);\n}",
    "fn main() {\n    println!(\"Hello from Rust!\");\n}",
]

for i, code in enumerate(code_samples):
    text = f"# Language: python\n{code}"
    encoding = tokenizer(text, truncation=True, padding="max_length", max_length=512, return_tensors="pt")
    samples.append({
        "input_ids": encoding["input_ids"].squeeze().tolist(),
        "attention_mask": encoding["attention_mask"].squeeze().tolist(),
        "data_type": "code",
        "metadata": {"language": "python", "source": "minimal"}
    })

# Add some conversation samples
conv_samples = [
    "Human: What is recursion?\n\nAssistant: Recursion is a programming technique where a function calls itself.",
    "Human: How do I sort a list?\n\nAssistant: You can use the built-in sort() method or the sorted() function.",
]

for i, conv in enumerate(conv_samples):
    encoding = tokenizer(conv, truncation=True, padding="max_length", max_length=512, return_tensors="pt")
    samples.append({
        "input_ids": encoding["input_ids"].squeeze().tolist(),
        "attention_mask": encoding["attention_mask"].squeeze().tolist(),
        "data_type": "conversation",
        "metadata": {"source": "minimal", "turns": 2}
    })

# Save dataset
output_path = Path("data/minimal_unified_dataset.json")
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w") as f:
    json.dump({
        "samples": samples,
        "config": {
            "max_length": 512,
            "data_types": ["code", "conversation"],
            "total_samples": len(samples)
        }
    }, f)

print(f"✅ Created minimal dataset with {len(samples)} samples")
EOF

echo ""
echo "🚀 Step 3: Submitting training job to Ray cluster..."

# Update the training script to use env vars
cat > train_minimal_sedd_env.py << 'EOF'
#!/usr/bin/env python3
"""
Minimal SEDD Training Script with Environment Variables
"""

import os
import sys
import json
import torch
import argparse
from pathlib import Path
from datetime import datetime
import logging

import ray
from ray import train
from ray.train import Checkpoint, ScalingConfig
from ray.train.torch import TorchTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_loop_per_worker(config):
    """Minimal training loop for testing"""
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import GPT2LMHeadModel, GPT2Config
    import torch.nn.functional as F

    # Get worker info
    rank = train.get_context().get_world_rank()
    world_size = train.get_context().get_world_size()
    local_rank = train.get_context().get_local_rank()

    # Setup device
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    logger.info(f"Worker {rank}/{world_size} using device: {device}")

    # Load minimal dataset
    dataset_path = Path("data/minimal_unified_dataset.json")
    if dataset_path.exists():
        with open(dataset_path, 'r') as f:
            data = json.load(f)
        logger.info(f"Loaded {len(data['samples'])} samples")

        # Convert loaded data to tensors
        input_ids = torch.tensor([s["input_ids"] for s in data["samples"]])
        attention_mask = torch.tensor([s["attention_mask"] for s in data["samples"]])
        dataset = TensorDataset(input_ids, attention_mask)
    else:
        # Create dummy data if file doesn't exist
        logger.info("Creating dummy data...")
        vocab_size = 50257
        seq_length = 512
        num_samples = 100

        input_ids = torch.randint(0, vocab_size, (num_samples, seq_length))
        attention_mask = torch.ones_like(input_ids)

        dataset = TensorDataset(input_ids, attention_mask)

    # Create distributed sampler
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
    )

    # Create dataloader
    train_loader = DataLoader(
        dataset,
        batch_size=4,  # Small batch for testing
        sampler=train_sampler,
        num_workers=0,
        pin_memory=True,
    )

    # Initialize small model
    logger.info(f"Worker {rank}: Initializing model...")
    gpt2_config = GPT2Config(
        vocab_size=50257,
        n_positions=512,
        n_embd=256,  # Small for testing
        n_layer=6,   # Small for testing
        n_head=8,
        n_inner=1024,
    )

    model = GPT2LMHeadModel(gpt2_config).to(device)

    # Wrap with DDP
    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[local_rank] if torch.cuda.is_available() else None,
        output_device=local_rank if torch.cuda.is_available() else None,
    )

    # Initialize optimizer
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)

    # Training loop
    logger.info(f"Worker {rank}: Starting training...")

    for epoch in range(3):  # Just 3 epochs for testing
        train_sampler.set_epoch(epoch)

        for batch_idx, (input_ids, attention_mask) in enumerate(train_loader):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids
            )

            loss = outputs.loss

            # Backward pass
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            # Report metrics
            if batch_idx % 5 == 0:
                metrics = {
                    "loss": loss.item(),
                    "epoch": epoch,
                    "batch": batch_idx,
                    "device": str(device),
                }

                train.report(metrics)

                logger.info(
                    f"Worker {rank} - Epoch {epoch}, Batch {batch_idx}: "
                    f"loss={loss.item():.4f}"
                )

        logger.info(f"Worker {rank}: Epoch {epoch} complete")

    logger.info(f"Worker {rank}: Training complete!")


def main():
    # Use environment variables
    ray_address = os.getenv("RAY_CLIENT_URL", "ray://<gpu-host>:30005")
    mlflow_uri = os.getenv("MLFLOW_UI_EXTERNAL", "http://<gpu-host>:30500")

    logger.info("🚀 Starting Minimal SEDD Training Test")
    logger.info(f"📡 Ray Address: {ray_address}")
    logger.info(f"📊 MLflow URI: {mlflow_uri}")

    # Initialize Ray
    logger.info(f"Connecting to Ray cluster at {ray_address}")
    ray.init(address=ray_address)

    # Show cluster resources
    resources = ray.cluster_resources()
    logger.info(f"Ray cluster resources: {resources}")

    # Create Ray trainer
    scaling_config = ScalingConfig(
        num_workers=2,
        use_gpu=True,
        resources_per_worker={
            "CPU": 2,
            "GPU": 1,
        }
    )

    trainer = TorchTrainer(
        train_loop_per_worker=train_loop_per_worker,
        train_loop_config={
            "test": True,
            "mlflow_uri": mlflow_uri,
        },
        scaling_config=scaling_config,
        run_config=train.RunConfig(
            name=f"minimal_sedd_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        ),
    )

    # Start training
    logger.info("🎯 Starting distributed training test...")
    result = trainer.fit()

    logger.info(f"✅ Training test complete! Final metrics: {result.metrics}")

    # Cleanup
    ray.shutdown()


if __name__ == "__main__":
    main()
EOF

# Test Ray connection with correct port
echo "Testing Ray connection..."
python3 -c "
import ray
import os
ray_url = os.getenv('RAY_CLIENT_URL', 'ray://<gpu-host>:30005')
try:
    ray.init(ray_url)
    print('✅ Ray connection successful!')
    print(f'   Resources: {ray.cluster_resources()}')
    ray.shutdown()
except Exception as e:
    print(f'❌ Ray connection failed: {e}')
    print(f'   Tried: {ray_url}')
"

# Submit job using Ray Dashboard API
echo ""
echo "Submitting training job via Ray Dashboard..."
ray job submit \
    --address "${RAY_DASHBOARD_URL}" \
    --runtime-env-json '{"working_dir": ".", "pip": ["torch", "transformers", "datasets", "mlflow"], "env_vars": {"RAY_CLIENT_URL": "'${RAY_CLIENT_URL}'", "MLFLOW_UI_EXTERNAL": "'${MLFLOW_UI_EXTERNAL}'"}}' \
    -- python train_minimal_sedd_env.py

echo ""
echo "📊 Training job submitted!"
echo ""
echo "🔍 Monitor your training at:"
echo "  - Ray Dashboard: ${RAY_DASHBOARD_URL}"
echo "  - MLflow: ${MLFLOW_UI_EXTERNAL}"
echo "  - Grafana: ${GRAFANA_URL_EXTERNAL}"
echo ""
echo "Check job status with: ray job status --address '${RAY_DASHBOARD_URL}'"
