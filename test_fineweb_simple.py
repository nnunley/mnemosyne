#!/usr/bin/env python3
import os

print("🔍 Testing fineweb-edu access methods")
print("====================================")

# Method 1: Basic streaming
try:
    from datasets import load_dataset

    print("\n📊 Method 1: Basic streaming...")
    dataset = load_dataset("HuggingFaceFW/fineweb-edu", split="train", streaming=True)
    print("✅ Success! Dataset loaded")
    sample = next(iter(dataset))
    print(f"Keys: {list(sample.keys())}")
except Exception as e:
    print(f"❌ Failed: {type(e).__name__}: {e}")

# Method 2: Without streaming
try:
    print("\n📊 Method 2: Load first 10 samples (no streaming)...")
    dataset = load_dataset("HuggingFaceFW/fineweb-edu", split="train[:10]")
    print(f"✅ Success! Loaded {len(dataset)} samples")
    print(f"Keys: {list(dataset[0].keys())}")
    print(f'Text preview: {dataset[0]["text"][:100]}...')
except Exception as e:
    print(f"❌ Failed: {type(e).__name__}: {e}")

# Method 3: Check dataset info
try:
    print("\n📊 Method 3: Get dataset info...")
    from datasets import load_dataset_builder

    builder = load_dataset_builder("HuggingFaceFW/fineweb-edu")
    print(f"✅ Dataset info:")
    print(f"   - Description: {builder.info.description[:100]}...")
    print(f"   - Features: {builder.info.features}")
except Exception as e:
    print(f"❌ Failed: {type(e).__name__}: {e}")

print("\n💾 Cache directory contents:")
os.system("ls -la /fast/hf_cache/ | head -10")
