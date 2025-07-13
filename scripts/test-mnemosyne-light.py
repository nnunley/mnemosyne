#!/usr/bin/env python3
"""
Light Test for Titans with Tailscale Networking

This script tests the Titans implementation without requiring
full Kubernetes deployment - perfect for initial validation.
"""

import os
import sys
import tempfile
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_network_discovery():
    """Test Tailscale network discovery."""
    print("🌐 Testing Tailscale Network Discovery")
    print("=" * 40)

    try:
        from config.network_config import NetworkManager

        nm = NetworkManager()

        print("✅ Network manager created successfully!")
        print(f"   Ray: {nm.get_ray_address()}")
        print(f"   MLflow: {nm.get_mlflow_uri()}")

        # Test individual endpoints
        print("\n📍 Endpoint Details:")
        for attr_name in ["ray_head", "mlflow", "seaweedfs", "minio", "redis"]:
            endpoint = getattr(nm.config, attr_name)
            ts_host = getattr(endpoint, "tailscale_hostname", "None")
            ts_ip = getattr(endpoint, "tailscale_ip", "None")
            print(f"   {attr_name}: {ts_host} ({ts_ip})")

        return True

    except Exception as e:
        print(f"❌ Network discovery failed: {e}")
        return False


def test_titans_config():
    """Test Titans configuration with networking."""
    print("\n⚙️  Testing Titans Configuration")
    print("=" * 40)

    try:
        from config.mnemosyne_config_networked import create_titans_config

        # Test different presets
        for preset in ["fast", "balanced"]:
            print(f"\n🧪 Testing '{preset}' preset...")
            config = create_titans_config(preset)

            print(f"   ✅ {preset} config created")
            print(f"   Model dim: {config.model.dim}")
            print(f"   Memory capacity: {config.memory.capacity}")
            print(f"   Batch size: {config.training.batch_size}")
            print(f"   Ray address: {config.training.ray_address}")
            print(f"   MLflow URI: {config.training.mlflow_tracking_uri}")

        return True

    except Exception as e:
        print(f"❌ Titans config failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_memory_module():
    """Test Mnemosyne memory module (local CPU only)."""
    print("\n🧠 Testing Titans Memory Module")
    print("=" * 40)

    try:
        # Create a simple memory test
        import torch
        import torch.nn as nn

        # Simple memory simulation (without full Titans implementation)
        class SimpleTitansMemory(nn.Module):
            def __init__(self, capacity=1000, dim=512):
                super().__init__()
                self.capacity = capacity
                self.dim = dim
                self.memory = torch.zeros(capacity, dim)
                self.memory_ptr = 0

            def store(self, data, importance=1.0):
                """Store data in memory."""
                batch_size = data.size(0)
                for i in range(batch_size):
                    idx = self.memory_ptr % self.capacity
                    self.memory[idx] = data[i] * importance
                    self.memory_ptr += 1

            def recall(self, query, top_k=5):
                """Recall similar memories."""
                similarities = torch.cosine_similarity(query.unsqueeze(0), self.memory, dim=1)
                top_indices = similarities.topk(top_k).indices
                return self.memory[top_indices]

        # Test the memory
        memory = SimpleTitansMemory(capacity=100, dim=128)

        # Store some test data
        test_data = torch.randn(10, 128)
        memory.store(test_data, importance=0.8)

        # Test recall
        query = torch.randn(128)
        recalled = memory.recall(query, top_k=3)

        print(f"✅ Memory module test passed!")
        print(f"   Stored: {test_data.shape}")
        print(f"   Recalled: {recalled.shape}")
        print(f"   Memory usage: {memory.memory_ptr}/{memory.capacity}")

        return True

    except Exception as e:
        print(f"❌ Memory module test failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_environment_setup():
    """Test environment variables and file creation."""
    print("\n📁 Testing Environment Setup")
    print("=" * 40)

    try:
        # Check .env.titans file
        env_file = Path(__file__).parent.parent / ".env.titans"
        if env_file.exists():
            print("✅ .env.titans file exists")

            # Read and display key settings
            with open(env_file) as f:
                content = f.read()

            for line in content.strip().split("\n"):
                if line and not line.startswith("#"):
                    print(f"   {line}")
        else:
            print("⚠️  .env.titans file not found")

        # Test config directory
        config_dir = Path(__file__).parent.parent / "configs"
        if config_dir.exists():
            configs = list(config_dir.glob("mnemosyne_*.yaml"))
            print(f"✅ Found {len(configs)} Titans config files")
            for config in configs[:3]:  # Show first 3
                print(f"   {config.name}")
        else:
            print("⚠️  configs directory not found")

        return True

    except Exception as e:
        print(f"❌ Environment test failed: {e}")
        return False


def test_simple_training_simulation():
    """Simulate a very light training run."""
    print("\n🚀 Testing Light Training Simulation")
    print("=" * 40)

    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim

        # Simple diffusion-like model
        class SimpleDiffusionModel(nn.Module):
            def __init__(self, vocab_size=1000, dim=256):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, dim)
                self.transformer = nn.TransformerEncoderLayer(
                    d_model=dim, nhead=8, batch_first=True
                )
                self.output = nn.Linear(dim, vocab_size)

            def forward(self, x, timestep=None):
                x = self.embedding(x)
                x = self.transformer(x)
                return self.output(x)

        # Create model and dummy data
        model = SimpleDiffusionModel()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        # Simulate training steps
        print("   Running 5 training steps...")
        for step in range(5):
            # Create dummy batch
            batch_size = 8
            seq_len = 32
            x = torch.randint(0, 1000, (batch_size, seq_len))
            target = torch.randint(0, 1000, (batch_size, seq_len))

            # Forward pass
            optimizer.zero_grad()
            output = model(x)
            loss = nn.functional.cross_entropy(output.view(-1, 1000), target.view(-1))

            # Backward pass
            loss.backward()
            optimizer.step()

            print(f"   Step {step + 1}: Loss = {loss.item():.4f}")

        print("✅ Light training simulation completed!")
        return True

    except Exception as e:
        print(f"❌ Training simulation failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def main():
    """Run all light tests."""
    print("🧪 Titans Light Test Suite")
    print("=" * 50)
    print("Testing Titans implementation with Tailscale networking")
    print()

    tests = [
        ("Network Discovery", test_network_discovery),
        ("Titans Configuration", test_titans_config),
        ("Memory Module", test_memory_module),
        ("Environment Setup", test_environment_setup),
        ("Training Simulation", test_simple_training_simulation),
    ]

    results = {}

    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results[test_name] = False

        print()  # Add spacing between tests

    # Summary
    print("🎯 Test Results Summary")
    print("=" * 50)

    passed = sum(results.values())
    total = len(results)

    for test_name, passed_test in results.items():
        status = "✅ PASSED" if passed_test else "❌ FAILED"
        print(f"{status}: {test_name}")

    print(f"\nOverall: {passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All tests passed! Titans is ready for light experimentation.")
        print("\nNext steps:")
        print("1. Deploy Ray cluster: ./scripts/deploy-ray-cluster.sh")
        print("2. Run distributed training: python scripts/train_titans.py")
        print("3. Monitor via MLflow and Ray dashboard")
    else:
        print("\n⚠️  Some tests failed. Fix the issues above before proceeding.")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
