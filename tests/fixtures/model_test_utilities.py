#!/usr/bin/env python3
"""
Reusable Model Testing Utilities

Extracted from spot-checking tests, these provide common patterns
for testing models, connections, and infrastructure.
"""

# Add project root to path
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).parent.parent.parent))

from src.models.mnemosyne_model import MnemosyneConfig, MnemosyneWithDiffusion, get_mnemosyne_small
from src.models.sedd_losses import ScoreEntropyLoss


class ModelTestUtilities:
    """Reusable utilities for testing models."""

    @staticmethod
    def create_test_mnemosyne_model(
        vocab_size: int = 1000, d_model: int = 256, use_memory: bool = False
    ) -> MnemosyneWithDiffusion:
        """Create a small Mnemosyne model for testing."""
        if use_memory:
            config = MnemosyneConfig(
                vocab_size=vocab_size,
                d_model=d_model,
                n_heads=8,
                n_layers=4,
                use_memory=True,
                memory_layers=[1, 3],
            )
        else:
            config = get_mnemosyne_small()
            config.vocab_size = vocab_size
            config.diffusion_config.vocab_size = vocab_size

        return MnemosyneWithDiffusion(config)

    @staticmethod
    def test_model_forward_pass(
        model: torch.nn.Module,
        vocab_size: int,
        batch_size: int = 2,
        seq_len: int = 16,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """Test basic forward pass of a model and return metrics."""
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = model.to(device)
        model.eval()

        # Create test input
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

        results = {}

        # Test standard forward pass
        with torch.no_grad():
            start_time = time.time()
            outputs = model(input_ids)
            forward_time = time.time() - start_time

            results["forward_time"] = forward_time
            results["output_shape"] = (
                outputs["logits"].shape if "logits" in outputs else outputs.shape
            )
            results["model_params"] = sum(p.numel() for p in model.parameters())
            results["success"] = True

        # Test diffusion forward if available
        if hasattr(model, "diffusion_forward") or "MnemosyneWithDiffusion" in str(type(model)):
            try:
                timesteps = torch.randint(0, 100, (batch_size,), device=device)
                with torch.no_grad():
                    diff_outputs = model(input_ids, timesteps=timesteps, labels=input_ids)
                    results["diffusion_loss"] = diff_outputs["loss"].item()
                    results["has_diffusion"] = True
            except Exception as e:
                results["diffusion_error"] = str(e)
                results["has_diffusion"] = False

        return results

    @staticmethod
    def test_loss_function_basic(
        loss_fn: torch.nn.Module,
        vocab_size: int,
        batch_size: int = 3,
        seq_len: int = 8,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """Test basic loss function computation."""
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Create mock data
        score_pred = torch.rand(batch_size, seq_len, vocab_size, device=device) + 0.1
        x_noisy = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
        x_clean = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
        transition_probs = F.softmax(
            torch.rand(batch_size, seq_len, vocab_size, device=device), dim=-1
        )

        results = {}

        try:
            # Test basic loss computation
            loss = loss_fn(score_pred, x_noisy, x_clean, transition_probs)
            results["loss_value"] = loss.item()
            results["loss_shape"] = loss.shape
            results["is_finite"] = torch.isfinite(loss).item()
            results["is_positive"] = (loss >= 0).item()

            # Test gradient computation
            score_pred_grad = score_pred.clone().requires_grad_(True)
            loss_grad = loss_fn(score_pred_grad, x_noisy, x_clean, transition_probs)
            loss_grad.backward()

            results["gradients_computed"] = score_pred_grad.grad is not None
            if score_pred_grad.grad is not None:
                results["gradient_norm"] = score_pred_grad.grad.norm().item()
                results["gradients_finite"] = torch.isfinite(score_pred_grad.grad).all().item()

            results["success"] = True

        except Exception as e:
            results["error"] = str(e)
            results["success"] = False

        return results


class InfrastructureTestUtilities:
    """Reusable utilities for testing infrastructure."""

    @staticmethod
    def test_ray_cluster_basic(address: str, timeout: int = 10) -> Dict[str, Any]:
        """Test basic Ray cluster connectivity."""
        import ray

        results = {
            "address": address,
            "connected": False,
            "resources": None,
            "test_function_works": False,
        }

        try:
            # Try to connect
            ray.init(address=address, ignore_reinit_error=True)
            results["connected"] = True

            # Get resources
            resources = ray.available_resources()
            results["resources"] = dict(resources)

            # Test remote function
            @ray.remote
            def test_remote_func():
                return "success"

            future = test_remote_func.remote()
            result = ray.get(future, timeout=timeout)
            results["test_function_works"] = result == "success"

            ray.shutdown()

        except Exception as e:
            results["error"] = str(e)
            try:
                ray.shutdown()
            except:
                pass

        return results

    @staticmethod
    def test_gpu_availability() -> Dict[str, Any]:
        """Test GPU availability and basic CUDA functionality."""
        results = {
            "cuda_available": torch.cuda.is_available(),
            "gpu_count": 0,
            "gpu_names": [],
            "memory_total": [],
            "cuda_version": None,
        }

        if torch.cuda.is_available():
            results["gpu_count"] = torch.cuda.device_count()
            results["cuda_version"] = torch.version.cuda

            for i in range(torch.cuda.device_count()):
                try:
                    results["gpu_names"].append(torch.cuda.get_device_name(i))
                    props = torch.cuda.get_device_properties(i)
                    results["memory_total"].append(props.total_memory)
                except Exception as e:
                    results["gpu_names"].append(f"Error: {e}")
                    results["memory_total"].append(0)

            # Test basic GPU operation
            try:
                test_tensor = torch.randn(10, 10).cuda()
                test_result = test_tensor @ test_tensor.t()
                results["gpu_compute_works"] = True
                results["gpu_compute_result_shape"] = test_result.shape
            except Exception as e:
                results["gpu_compute_works"] = False
                results["gpu_compute_error"] = str(e)

        return results


# Export utilities
__all__ = ["ModelTestUtilities", "InfrastructureTestUtilities"]
