#!/bin/bash
set -e

echo "📦 Packaging SEDD for Stage 1 training..."

# Create a clean temporary directory
TEMP_DIR=$(mktemp -d)
echo "📁 Using temp directory: $TEMP_DIR"

# Copy only essential files
echo "📋 Copying source files..."
cp -r /home/user/development/diffusion_model/src $TEMP_DIR/
cp -r /home/user/development/diffusion_model/configs $TEMP_DIR/
cp /home/user/development/diffusion_model/train.py $TEMP_DIR/
cp /home/user/development/diffusion_model/setup.py $TEMP_DIR/

# Create __init__.py files if missing
touch $TEMP_DIR/__init__.py
touch $TEMP_DIR/src/__init__.py

# Create a simple runner script
cat > $TEMP_DIR/run_training.py << 'EOF'
#!/usr/bin/env python3
import os
import sys
import subprocess

# Add current directory to Python path
sys.path.insert(0, os.getcwd())

# Install the package locally
print("📦 Installing package...")
subprocess.run([sys.executable, "-m", "pip", "install", "-e", "."], check=True)

# Now run the training
print("🚀 Starting training...")
from train import main

# Set the config path
sys.argv = ["train.py", "--config", "configs/sedd_exercism_production.yaml"]
main()
EOF

# Create archive
cd $TEMP_DIR
tar -czf /tmp/sedd_package.tar.gz .

echo "🚀 Submitting to Ray cluster..."

# Submit the job
ray job submit \
    --address http://<gpu-host>:31011 \
    --working-dir /tmp/sedd_package.tar.gz \
    --runtime-env-json '{"pip": ["torch>=2.0.0", "transformers>=4.30.0", "datasets>=2.14.0", "mlflow>=2.9.0", "einops", "scipy", "omegaconf", "pydantic", "tensorboard>=2.16.0", "accelerate", "sentencepiece", "tiktoken", "wandb"]}' \
    -- python run_training.py

# Cleanup
rm -rf $TEMP_DIR
