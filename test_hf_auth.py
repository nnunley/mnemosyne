#!/usr/bin/env python3
"""Test HuggingFace authentication and dataset access."""

import os
os.environ['HF_TOKEN'] = '<HF_TOKEN>'

from huggingface_hub import HfApi, login
from datasets import load_dataset

print("🔍 Testing HuggingFace Authentication")
print("=" * 40)

# Test login
token = os.environ.get('HF_TOKEN')
print(f"🔑 Token: {token[:10]}...")

try:
    login(token=token)
    print("✅ Login successful!")
except Exception as e:
    print(f"❌ Login failed: {e}")

# Test API access
try:
    api = HfApi()
    user_info = api.whoami(token=token)
    print(f"👤 Logged in as: {user_info['name']}")
except Exception as e:
    print(f"❌ API access failed: {e}")

# Test dataset access with known working datasets
print("\n📊 Testing dataset access...")

# Try a simple public dataset first
try:
    print("\n1️⃣ Testing public dataset (imdb)...")
    dataset = load_dataset("imdb", split="train[:10]")
    print(f"✅ IMDB loaded: {len(dataset)} samples")
except Exception as e:
    print(f"❌ IMDB failed: {e}")

# Try fineweb-edu with explicit authentication
try:
    print("\n2️⃣ Testing fineweb-edu with auth...")
    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        split="train[:10]",
        token=token,
        trust_remote_code=True  # Sometimes needed
    )
    print(f"✅ fineweb-edu loaded: {len(dataset)} samples")
    print(f"   Keys: {list(dataset[0].keys())}")
except Exception as e:
    print(f"❌ fineweb-edu failed: {e}")
    
# Try the-stack-v2-dedup
try:
    print("\n3️⃣ Testing the-stack-v2-dedup...")
    dataset = load_dataset(
        "bigcode/the-stack-v2-dedup",
        data_dir="data/python",
        split="train[:10]",
        token=token
    )
    print(f"✅ the-stack-v2-dedup loaded: {len(dataset)} samples")
except Exception as e:
    print(f"❌ the-stack-v2-dedup failed: {e}")

print("\n✅ Test complete!")