#!/usr/bin/env python3
"""Test the training environment setup."""

import os
import sys

print("🔍 Testing Training Environment")
print("=" * 50)

# Set environment
os.environ['PYTHONPATH'] = '/home/ray:/home/ray/src'
os.environ['HF_TOKEN'] = '<HF_TOKEN>'
os.environ['HF_HOME'] = '/fast/huggingface'
os.environ['HF_DATASETS_CACHE'] = '/fast/hf_cache'
os.environ['MLFLOW_TRACKING_URI'] = 'http://<gpu-host>:30500'

sys.path.insert(0, '/home/ray')

# Test imports
print("\n📦 Testing imports...")
try:
    import torch
    print(f"✅ PyTorch {torch.__version__}")
    print(f"   CUDA available: {torch.cuda.is_available()}")
except Exception as e:
    print(f"❌ PyTorch: {e}")

try:
    import transformers
    print(f"✅ Transformers {transformers.__version__}")
except Exception as e:
    print(f"❌ Transformers: {e}")

try:
    import datasets
    print(f"✅ Datasets {datasets.__version__}")
except Exception as e:
    print(f"❌ Datasets: {e}")

try:
    from huggingface_hub import login, HfApi
    login(token=os.environ['HF_TOKEN'])
    api = HfApi()
    user = api.whoami()
    print(f"✅ HuggingFace Hub - logged in as {user['name']}")
except Exception as e:
    print(f"❌ HuggingFace Hub: {e}")

# Test training imports
print("\n📚 Testing training modules...")
try:
    from src.training.staged_trainer import MultiStageTrainer
    print("✅ MultiStageTrainer imported")
except Exception as e:
    print(f"❌ MultiStageTrainer: {e}")

try:
    from src.data.smollm3_dataloader import SmolLM3DatasetMixer
    print("✅ SmolLM3DatasetMixer imported")
except Exception as e:
    print(f"❌ SmolLM3DatasetMixer: {e}")

# Test config loading
print("\n📄 Testing config loading...")
try:
    from src.config.training_config import validate_and_load_config
    config = validate_and_load_config("configs/stage1_minimal.yaml.j2", environment="development")
    print(f"✅ Config loaded: {config.experiment.name}")
except Exception as e:
    print(f"❌ Config loading: {e}")

# Test directory permissions
print("\n📁 Testing directory permissions...")
test_dirs = [
    "/fast/datasets",
    "/fast/checkpoints",
    "/fast/hf_cache",
    "/home/ray/datasets"
]

for dir_path in test_dirs:
    try:
        os.makedirs(dir_path, exist_ok=True)
        test_file = os.path.join(dir_path, "test.txt")
        with open(test_file, "w") as f:
            f.write("test")
        os.remove(test_file)
        print(f"✅ {dir_path} - writable")
    except Exception as e:
        print(f"❌ {dir_path} - {e}")

print("\n✅ Environment test complete!")