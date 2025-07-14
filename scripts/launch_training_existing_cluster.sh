#!/bin/bash
set -e

echo "🚀 Launching SEDD Training on Existing Ray Cluster"
echo "=================================================="

# Configuration
export KUBECONFIG=~/.kube/k3s-workstation-config
NODE_IP="<gpu-host>"
RAY_ADDRESS="ray://${NODE_IP}:30001"
MLFLOW_URI="http://${NODE_IP}:30500"

echo "📊 Step 1: Checking Ray cluster status..."
kubectl get raycluster -A
echo ""

echo "🔍 Ray pods:"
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

# Test Ray connection first
echo "Testing Ray connection..."
python3 -c "
import ray
try:
    ray.init('${RAY_ADDRESS}')
    print('✅ Ray connection successful!')
    print(f'   Resources: {ray.cluster_resources()}')
    ray.shutdown()
except Exception as e:
    print(f'❌ Ray connection failed: {e}')
"

# Submit the training job
echo ""
echo "Submitting training job..."
ray job submit \
    --address "${RAY_ADDRESS}" \
    --runtime-env-json '{"working_dir": ".", "pip": ["torch", "transformers", "datasets", "mlflow", "ray[train]"]}' \
    -- python train_minimal_sedd.py \
    --ray-address "${RAY_ADDRESS}" \
    --mlflow-uri "${MLFLOW_URI}" \
    --num-workers 2 \
    --use-gpu

echo ""
echo "📊 Training job submitted!"
echo ""
echo "🔍 Monitor your training at:"
echo "  - Ray Dashboard: http://${NODE_IP}:30265"
echo "  - MLflow: http://${NODE_IP}:30500"
echo "  - Grafana: http://${NODE_IP}:30301"
echo ""
echo "Run 'ray job status' to check job progress"
