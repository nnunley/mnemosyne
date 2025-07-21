#!/usr/bin/env python3
"""Simple dataset download script with HF authentication."""

import os
os.environ['HF_TOKEN'] = '<HF_TOKEN>'
os.environ['HF_HOME'] = '/fast/huggingface'
os.environ['HF_DATASETS_CACHE'] = '/fast/hf_cache'

from datasets import load_dataset
from pathlib import Path

print("🚀 SmolLM3 Dataset Download")
print("=" * 40)

# Create directories
base_dir = Path("/fast/datasets/smollm3")
try:
    base_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 Created base directory: {base_dir}")
except Exception as e:
    print(f"⚠️  Directory creation: {e}")
    # Try user home directory as fallback
    base_dir = Path.home() / "datasets" / "smollm3"
    base_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 Using fallback directory: {base_dir}")

# Test datasets - start small
test_datasets = [
    {
        "name": "fineweb-edu-sample",
        "path": "HuggingFaceFW/fineweb-edu-sample",  # Try sample version
        "config": None,
        "samples": 100
    },
    {
        "name": "the-stack-smol",
        "path": "bigcode/the-stack-smol",  # Smaller version
        "config": None,
        "samples": 100
    }
]

token = os.environ.get('HF_TOKEN')
print(f"🔑 Using token: {token[:10]}...")

for dataset_info in test_datasets:
    print(f"\n📥 Downloading {dataset_info['name']}...")
    try:
        # Load dataset
        if dataset_info['config']:
            dataset = load_dataset(
                dataset_info['path'],
                dataset_info['config'],
                split=f"train[:{dataset_info['samples']}]",
                token=token
            )
        else:
            dataset = load_dataset(
                dataset_info['path'],
                split=f"train[:{dataset_info['samples']}]",
                token=token
            )
        
        # Save
        save_dir = base_dir / dataset_info['name']
        save_dir.mkdir(parents=True, exist_ok=True)
        dataset.save_to_disk(str(save_dir / "data"))
        
        print(f"✅ Saved {len(dataset)} samples")
        print(f"   Keys: {list(dataset[0].keys())}")
        
    except Exception as e:
        print(f"❌ Failed: {e}")

print(f"\n📊 Downloaded datasets:")
os.system(f"ls -la {base_dir}")

print("\n✅ Done!")