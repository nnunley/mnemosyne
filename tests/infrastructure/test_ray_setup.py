"""
Test suite for Ray cluster infrastructure setup.
Verifies that Ray is properly configured for distributed training.
"""

import os
from typing import Any, Dict

import pytest
import ray
import torch


class TestRayInfrastructure:
    """Test Ray cluster setup and resource availability."""

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        """Setup and cleanup for each test."""
        # Shutdown any existing Ray instance
        if ray.is_initialized():
            ray.shutdown()
        yield
        # Cleanup after test
        if ray.is_initialized():
            ray.shutdown()

    def test_local_ray_initialization(self):
        """Test that Ray can initialize locally."""
        # Initialize Ray locally
        ray.init(num_cpus=2, num_gpus=0)

        # Check initialization
        assert ray.is_initialized()

        # Check resources
        resources = ray.cluster_resources()
        assert resources["CPU"] >= 2
        assert "memory" in resources
        assert "object_store_memory" in resources

    def test_ray_cluster_resources(self):
        """Test Ray cluster resource detection."""
        # Initialize Ray (local mode for testing)
        ray.init(num_cpus=4, num_gpus=0)

        resources = ray.cluster_resources()

        # Verify CPU resources
        assert "CPU" in resources
        assert resources["CPU"] >= 1.0

        # Verify memory resources
        assert "memory" in resources
        assert resources["memory"] > 0

        # Check available resources
        available = ray.available_resources()
        assert "CPU" in available

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available")
    def test_gpu_visibility(self):
        """Test GPU visibility through Ray."""
        # Initialize Ray with GPU
        ray.init(num_gpus=1)

        @ray.remote(num_gpus=1)
        def check_gpu():
            return {
                "cuda_available": torch.cuda.is_available(),
                "cuda_device_count": torch.cuda.device_count(),
                "cuda_device_name": torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None,
            }

        # Execute remote function
        result = ray.get(check_gpu.remote())

        assert result["cuda_available"] is True
        assert result["cuda_device_count"] >= 1
        assert result["cuda_device_name"] is not None

    def test_ray_remote_function_execution(self):
        """Test basic Ray remote function execution."""
        ray.init(num_cpus=2)

        @ray.remote
        def simple_task(x):
            return x * 2

        # Test single task
        result = ray.get(simple_task.remote(21))
        assert result == 42

        # Test multiple tasks
        futures = [simple_task.remote(i) for i in range(10)]
        results = ray.get(futures)
        assert results == [i * 2 for i in range(10)]

    def test_ray_actor_creation(self):
        """Test Ray actor creation and method calls."""
        ray.init(num_cpus=2)

        @ray.remote
        class Counter:
            def __init__(self):
                self.count = 0

            def increment(self):
                self.count += 1
                return self.count

            def get_count(self):
                return self.count

        # Create actor
        counter = Counter.remote()

        # Test method calls
        assert ray.get(counter.increment.remote()) == 1
        assert ray.get(counter.increment.remote()) == 2
        assert ray.get(counter.get_count.remote()) == 2

    def test_ray_object_store(self):
        """Test Ray object store functionality."""
        ray.init(num_cpus=2)

        # Put object in store
        data = torch.randn(100, 100)
        ref = ray.put(data)

        # Retrieve object
        retrieved = ray.get(ref)
        assert torch.equal(data, retrieved)

        # Test with large object
        large_data = torch.randn(1000, 1000)
        large_ref = ray.put(large_data)
        large_retrieved = ray.get(large_ref)
        assert torch.equal(large_data, large_retrieved)

    def test_ray_torch_integration(self):
        """Test Ray integration with PyTorch tensors."""
        ray.init(num_cpus=2)

        @ray.remote
        def process_tensor(tensor):
            # Perform computation
            result = tensor @ tensor.T
            return result.mean().item()

        # Create tensor
        tensor = torch.randn(50, 50)

        # Process remotely
        result = ray.get(process_tensor.remote(tensor))

        # Verify result
        expected = (tensor @ tensor.T).mean().item()
        assert abs(result - expected) < 1e-6


class TestRayClusterConfiguration:
    """Test Ray cluster configuration for distributed setup."""

    def test_cluster_config_validation(self):
        """Test cluster configuration structure."""
        config = {
            "cluster_name": "mercury-sedd",
            "head_node": {
                "node_ip": "localhost",
                "resources": {"CPU": 8, "memory": 16e9},
            },
            "worker_nodes": [
                {
                    "node_ip": "worker.local",
                    "resources": {"CPU": 16, "GPU": 2, "memory": 64e9},
                }
            ],
        }

        # Validate structure
        assert "cluster_name" in config
        assert "head_node" in config
        assert "worker_nodes" in config

        # Validate head node
        head = config["head_node"]
        assert "node_ip" in head
        assert "resources" in head
        assert head["resources"]["CPU"] == 8
        assert head["resources"]["memory"] == 16e9

        # Validate worker nodes
        assert len(config["worker_nodes"]) > 0
        worker = config["worker_nodes"][0]
        assert worker["resources"]["GPU"] == 2

    def test_environment_detection(self):
        """Test environment detection for Ray setup."""
        # Check if we're on Mac or Linux
        import platform

        system = platform.system()

        assert system in ["Darwin", "Linux"]

        # Check CPU count
        import multiprocessing

        cpu_count = multiprocessing.cpu_count()
        assert cpu_count > 0

        # Check available memory
        import psutil

        memory = psutil.virtual_memory()
        assert memory.total > 0
        assert memory.available > 0


@pytest.mark.integration
class TestRayDistributedSetup:
    """Integration tests for distributed Ray setup."""

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        """Setup and cleanup for each test."""
        # Shutdown any existing Ray instance
        if ray.is_initialized():
            ray.shutdown()
        yield
        # Cleanup after test
        if ray.is_initialized():
            ray.shutdown()

    @pytest.mark.skipif(
        os.getenv("SKIP_DISTRIBUTED_TESTS", "true").lower() == "true",
        reason="Distributed tests require cluster setup",
    )
    def test_distributed_cluster_connection(self):
        """Test connection to distributed Ray cluster."""
        # This test would connect to an actual distributed cluster
        # Skip by default since it requires external setup
        pass

    def test_ray_train_compatibility(self):
        """Test Ray Train API compatibility."""
        ray.init(num_cpus=2)

        from ray import train
        from ray.train import ScalingConfig

        # Test scaling config creation
        scaling_config = ScalingConfig(
            num_workers=1, use_gpu=False, resources_per_worker={"CPU": 1}
        )

        assert scaling_config.num_workers == 1
        assert scaling_config.use_gpu is False

    def test_ray_data_loading(self):
        """Test Ray Data API for distributed data loading."""
        import ray as ray_lib

        ray_lib.init(num_cpus=2)

        import ray.data

        # Create simple dataset with dict structure for consistency
        data = [{"item": i} for i in range(100)]
        dataset = ray.data.from_items(data)

        # Test basic operations
        assert dataset.count() == 100

        # Test batching
        batches = list(dataset.iter_batches(batch_size=10))
        assert len(batches) == 10

        # Test map operation
        doubled = dataset.map(lambda x: {"item": x["item"] * 2})
        doubled_items = [row["item"] for row in doubled.take(5)]
        # Note: Ray data ordering may vary, so we check if the items are correctly doubled
        expected_first_five = [0, 2, 4, 6, 8]
        assert sorted(doubled_items) == sorted(expected_first_five)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
