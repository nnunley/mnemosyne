#!/bin/bash
# Simple training submission script that works around packaging issues

set -e

RAY_ADDRESS="${RAY_ADDRESS:-http://<gpu-host>:31265}"
CONFIG_FILE="${1:-configs/sedd_7hr_training.yaml}"

echo "🚀 Submitting SEDD training to Ray cluster"
echo "📡 Ray dashboard: $RAY_ADDRESS"
echo "📁 Config: $CONFIG_FILE"

# Submit with minimal dependencies, let Ray install them
ray job submit \
    --address "$RAY_ADDRESS" \
    --working-dir . \
    --runtime-env-json '{
        "pip": [
            "torch>=2.0.0",
            "transformers>=4.30.0",
            "numpy>=1.21.0",
            "scipy>=1.10.0",
            "pyyaml>=6.0",
            "mlflow>=2.0.0",
            "datasets>=2.12.0",
            "tqdm>=4.65.0",
            "tensorboard>=2.16.0",
            "pydantic>=2.0.0"
        ],
        "env_vars": {
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1"
        },
        "excludes": [
            "__pycache__",
            "*.pyc",
            ".git",
            ".pytest_cache",
            "logs/",
            "checkpoints/",
            "*.egg-info",
            ".venv/",
            "docs/",
            "tests/",
            "*.md"
        ]
    }' \
    -- python train_sedd_pydantic.py --config "$CONFIG_FILE"

echo ""
echo "✅ Job submitted. Use 'ray job list' to see status"