#!/usr/bin/env python3
"""Test SmolLM3 dataset loading"""

import os
os.environ["HF_DATASETS_CACHE"] = "/fast/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "/fast/transformers_cache"

print("🔍 Testing SmolLM3 dataset loading...")

# Test basic imports
try:
    from datasets import load_dataset
    print("✅ datasets library imported")
except Exception as e:
    print(f"❌ Failed to import datasets: {e}")
    exit(1)

# Test loading a small sample
try:
    print("\n📊 Loading a small sample from fineweb-edu...")
    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu", 
        split="train",
        streaming=True
    )
    print("✅ Dataset loaded in streaming mode")
    
    # Get first sample
    first_sample = next(iter(dataset))
    print(f"\n📝 First sample keys: {list(first_sample.keys())}")
    print(f"📏 Text length: {len(first_sample.get('text', ''))}")
    
except Exception as e:
    print(f"❌ Failed to load dataset: {e}")
    
# Test SmolLM3DatasetMixer
try:
    print("\n🔄 Testing SmolLM3DatasetMixer...")
    import sys
    sys.path.append('/home/ray')
    from src.data.smollm3_dataloader import SmolLM3DatasetMixer, DatasetConfig
    
    mixer = SmolLM3DatasetMixer(tokenizer_name="gpt2")
    print("✅ SmolLM3DatasetMixer created")
    
    # Create minimal config
    configs = [
        DatasetConfig(
            name="fineweb_edu_sample",
            path="HuggingFaceFW/fineweb-edu",
            weight=0.7,
            type="web",
            source="huggingface"
        ),
        DatasetConfig(
            name="exercism_local",
            path="/home/ray/data/cache/exercism_training_data.json",
            weight=0.3,
            type="code",
            source="local"
        )
    ]
    
    print("📊 Creating mixed dataset...")
    mixed_dataset = mixer.create_mixed_dataset(configs, streaming=True)
    print("✅ Mixed dataset created")
    
    # Get first tokenized sample
    tokenized = mixed_dataset.map(mixer.tokenize_function, batched=True)
    first_tokenized = next(iter(tokenized))
    print(f"\n🔢 First tokenized sample shape: {first_tokenized['input_ids'].shape if hasattr(first_tokenized['input_ids'], 'shape') else 'scalar'}")
    
except Exception as e:
    print(f"❌ Failed SmolLM3DatasetMixer test: {e}")
    import traceback
    traceback.print_exc()

print("\n✅ Test complete!")