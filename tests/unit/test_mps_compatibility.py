"""
Tests for MPS (Apple Silicon) device compatibility.
"""

import pytest
import torch

from src.models.discrete_diffusion import DiscreteForwardProcess, UniformTransitionMatrix
from src.utils import DeviceManager


class TestMPSCompatibility:
    """Test MPS device compatibility fixes."""

    def test_device_manager_optimal_dtype(self):
        """Test DeviceManager returns correct dtypes for different devices."""
        # Test CUDA
        cuda_dtype = DeviceManager.get_optimal_dtype("cuda")
        assert cuda_dtype == torch.bfloat16

        # Test MPS
        mps_dtype = DeviceManager.get_optimal_dtype("mps")
        assert mps_dtype == torch.float32

        # Test CPU
        cpu_dtype = DeviceManager.get_optimal_dtype("cpu")
        assert cpu_dtype == torch.float32

    def test_device_manager_ensure_compatible_dtype(self):
        """Test dtype compatibility enforcement."""
        # Test float64 conversion for MPS
        tensor_f64 = torch.tensor([1.0, 2.0], dtype=torch.float64)
        compatible_tensor = DeviceManager.ensure_compatible_dtype(tensor_f64, "mps")
        assert compatible_tensor.dtype == torch.float32

        # Test bfloat16 conversion for MPS
        if hasattr(torch, "bfloat16"):
            tensor_bf16 = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
            compatible_tensor = DeviceManager.ensure_compatible_dtype(tensor_bf16, "mps")
            assert compatible_tensor.dtype == torch.float32

        # Test CUDA should preserve bfloat16
        if hasattr(torch, "bfloat16"):
            tensor_bf16 = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
            compatible_tensor = DeviceManager.ensure_compatible_dtype(tensor_bf16, "cuda")
            assert compatible_tensor.dtype == torch.bfloat16

    def test_discrete_diffusion_no_float64(self):
        """Test that discrete diffusion doesn't use float64."""
        # Create transition matrix
        matrix = UniformTransitionMatrix(vocab_size=100, device=torch.device("cpu"))

        # Create forward process with cosine schedule (the problematic one)
        process = DiscreteForwardProcess(
            transition_matrix=matrix, schedule_type="cosine", num_timesteps=1000
        )

        # Check that no buffers use float64
        for name, buffer in process.named_buffers():
            assert buffer.dtype != torch.float64, f"Buffer {name} still uses float64"

    @pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
    def test_discrete_diffusion_mps_device(self):
        """Test discrete diffusion works on MPS device."""
        device = torch.device("mps")

        # Create transition matrix on MPS
        matrix = UniformTransitionMatrix(vocab_size=10, device=device)

        # Create forward process
        process = DiscreteForwardProcess(
            transition_matrix=matrix, schedule_type="cosine", num_timesteps=100
        )

        # Test forward pass
        x_clean = torch.randint(0, 10, (2, 8), device=device)
        t = torch.randint(0, 100, (2,), device=device)

        # This should not raise an error
        x_noisy = process.q_sample(x_clean, t)

        assert x_noisy.shape == x_clean.shape
        assert x_noisy.device.type == device.type

    @pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
    def test_matrix_exponential_mps(self):
        """Test matrix exponential works on MPS."""
        device = torch.device("mps")

        matrix = UniformTransitionMatrix(vocab_size=5, device=device)

        # Test with various rate values
        rates = torch.tensor([0.1, 0.5, 1.0, 2.0], device=device)

        # This should not raise dtype errors
        result = matrix.matrix_exponential(rates)

        assert result.shape == (4, 5, 5)
        assert result.device.type == device.type
        assert result.dtype == torch.float32  # Should be float32 on MPS

        # Check that probabilities sum to 1
        row_sums = result.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)

    def test_ar_adapter_dtype_selection(self):
        """Test AR adapter chooses correct dtype for different devices."""
        from src.utils import DeviceManager

        # Test device manager directly (which is what AR adapter uses)
        mps_dtype = DeviceManager.get_optimal_dtype("mps")
        cuda_dtype = DeviceManager.get_optimal_dtype("cuda")
        cpu_dtype = DeviceManager.get_optimal_dtype("cpu")

        assert mps_dtype == torch.float32
        assert cuda_dtype == torch.bfloat16
        assert cpu_dtype == torch.float32


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
