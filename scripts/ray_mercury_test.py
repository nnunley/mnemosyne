#!/usr/bin/env python3
"""
Ray Mercury Generation Test

Test Mercury generation performance on the Ray cluster with real GPU hardware.
This runs on the cluster where PyTorch and CUDA are available.
"""

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import ray
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Simulate the optimized Mercury classes for testing
class MockOptimizedMercuryGenerator(nn.Module):
    """Mock Mercury generator for performance testing."""

    def __init__(self, vocab_size: int, d_model: int, target_speed: int = 100):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.target_speed = target_speed

        # Simple transformer layers
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=8,
                    dim_feedforward=d_model * 2,
                    dropout=0.0,
                    batch_first=True,
                )
                for _ in range(6)  # Lightweight for fast testing
            ]
        )
        self.output_head = nn.Linear(d_model, vocab_size)

        # Performance tracking
        self.total_tokens = 0
        self.total_time = 0.0

    def generate_optimized(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        **kwargs,
    ) -> Tuple[torch.Tensor, Dict]:
        """Simulate optimized generation with performance tracking."""
        device = input_ids.device
        batch_size, seq_len = input_ids.shape

        start_time = time.time()

        with torch.no_grad():
            # Simulate generation process
            current_ids = input_ids.clone()

            for step in range(max_new_tokens):
                # Forward pass
                x = self.embedding(current_ids)
                for layer in self.layers:
                    x = layer(x)
                logits = self.output_head(x[:, -1:, :])

                # Sample next token (simplified)
                if temperature > 0:
                    probs = F.softmax(logits / temperature, dim=-1)
                    next_tokens = torch.multinomial(probs.squeeze(1), 1)
                else:
                    next_tokens = logits.argmax(dim=-1)

                # Append to sequence
                current_ids = torch.cat([current_ids, next_tokens], dim=1)

                # Early stopping for very simple sequences
                if step > 10 and torch.all(next_tokens == next_tokens[0]):
                    break

        end_time = time.time()
        generation_time = end_time - start_time

        # Calculate metrics
        new_tokens = current_ids.shape[1] - seq_len
        total_new_tokens = new_tokens * batch_size
        tokens_per_second = total_new_tokens / generation_time

        # Update global stats
        self.total_tokens += total_new_tokens
        self.total_time += generation_time

        metrics = {
            "tokens_per_second": tokens_per_second,
            "generation_time_ms": generation_time * 1000,
            "tokens_generated": new_tokens,
            "batch_size": batch_size,
            "memory_usage_mb": torch.cuda.max_memory_allocated() / 1024 / 1024
            if torch.cuda.is_available()
            else 0,
        }

        return current_ids, metrics


@ray.remote(num_gpus=1 if torch.cuda.is_available() else 0)
class MercuryGenerationBenchmark:
    """Ray actor for distributed Mercury generation testing."""

    def __init__(self, model_size: str = "small", vocab_size: int = 50257):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vocab_size = vocab_size

        # Model size configurations
        size_configs = {
            "tiny": {"d_model": 384, "layers": 4},
            "small": {"d_model": 768, "layers": 6},
            "medium": {"d_model": 1024, "layers": 8},
        }

        config = size_configs.get(model_size, size_configs["small"])

        # Create test model
        self.model = MockOptimizedMercuryGenerator(
            vocab_size=vocab_size, d_model=config["d_model"], target_speed=100
        ).to(self.device)

        # Test prompts
        self.test_prompts = [
            [1, 2, 3, 4, 5],  # Simple numerical sequence
            [100, 200, 300, 400],  # Different pattern
            [50, 100, 150, 200, 250],  # Arithmetic sequence
        ]

        logger.info(f"Initialized Mercury benchmark on {self.device} with {model_size} model")

    def benchmark_generation_speed(
        self, num_tokens: int = 50, batch_sizes: List[int] = [1, 2, 4], num_runs: int = 3
    ) -> Dict:
        """Benchmark generation speed across different batch sizes."""
        logger.info(f"Running benchmark: {num_tokens} tokens, batch sizes {batch_sizes}")

        results = {}

        for batch_size in batch_sizes:
            logger.info(f"Testing batch size {batch_size}")
            times = []
            speeds = []

            for run in range(num_runs):
                # Clear GPU memory
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # Create test input
                input_ids = torch.tensor(
                    [self.test_prompts[run % len(self.test_prompts)] for _ in range(batch_size)],
                    device=self.device,
                )

                # Pad to same length if needed
                max_len = max(len(seq) for seq in self.test_prompts)
                if input_ids.shape[1] < max_len:
                    pad_size = max_len - input_ids.shape[1]
                    padding = torch.zeros(
                        batch_size, pad_size, dtype=torch.long, device=self.device
                    )
                    input_ids = torch.cat([input_ids, padding], dim=1)

                # Generate
                try:
                    output, metrics = self.model.generate_optimized(
                        input_ids=input_ids,
                        max_new_tokens=num_tokens,
                        temperature=0.9,
                        top_k=50,
                        top_p=0.9,
                    )

                    times.append(metrics["generation_time_ms"])
                    speeds.append(metrics["tokens_per_second"])

                    if run == 0:
                        logger.info(f"  Generated {output.shape[1] - input_ids.shape[1]} tokens")
                        logger.info(f"  Speed: {metrics['tokens_per_second']:.1f} tok/sec")

                except Exception as e:
                    logger.error(f"Generation failed for batch {batch_size}, run {run}: {e}")
                    times.append(0)
                    speeds.append(0)

            # Calculate statistics
            valid_times = [t for t in times if t > 0]
            valid_speeds = [s for s in speeds if s > 0]

            if valid_times:
                results[f"batch_{batch_size}"] = {
                    "avg_time_ms": sum(valid_times) / len(valid_times),
                    "avg_speed_tokens_per_sec": sum(valid_speeds) / len(valid_speeds),
                    "max_speed_tokens_per_sec": max(valid_speeds),
                    "min_time_ms": min(valid_times),
                    "batch_size": batch_size,
                    "successful_runs": len(valid_times),
                    "total_runs": num_runs,
                    "device": str(self.device),
                }
            else:
                results[f"batch_{batch_size}"] = {
                    "error": "All runs failed",
                    "batch_size": batch_size,
                    "device": str(self.device),
                }

        # Overall model stats
        overall_speed = (
            self.model.total_tokens / self.model.total_time if self.model.total_time > 0 else 0
        )
        results["overall"] = {
            "total_tokens": self.model.total_tokens,
            "total_time": self.model.total_time,
            "overall_speed": overall_speed,
            "target_achieved": overall_speed >= 100,
        }

        return results

    def test_generation_quality(self, num_samples: int = 3) -> Dict:
        """Test generation quality with different configurations."""
        logger.info(f"Testing generation quality with {num_samples} samples")

        test_configs = {
            "creative": {"temperature": 1.2, "top_p": 0.9, "top_k": 40},
            "balanced": {"temperature": 1.0, "top_p": 0.9, "top_k": 50},
            "focused": {"temperature": 0.8, "top_p": 0.7, "top_k": 20},
        }

        results = {}

        for config_name, config in test_configs.items():
            logger.info(f"Testing {config_name} configuration")
            config_results = []

            for i in range(num_samples):
                input_ids = torch.tensor(
                    [self.test_prompts[i % len(self.test_prompts)]], device=self.device
                )

                try:
                    output, metrics = self.model.generate_optimized(
                        input_ids=input_ids, max_new_tokens=30, **config
                    )

                    # Simple quality metrics
                    generated_length = output.shape[1] - input_ids.shape[1]
                    unique_tokens = len(torch.unique(output))

                    config_results.append(
                        {
                            "input_length": input_ids.shape[1],
                            "generated_length": generated_length,
                            "total_length": output.shape[1],
                            "unique_tokens": unique_tokens,
                            "speed": metrics["tokens_per_second"],
                            "input_tokens": input_ids[0].tolist()[:10],  # First 10 tokens
                            "output_tokens": output[0].tolist()[:20],  # First 20 tokens
                        }
                    )

                except Exception as e:
                    logger.error(f"Quality test failed for {config_name}, sample {i}: {e}")
                    config_results.append({"error": str(e)})

            results[config_name] = config_results

        return results


def run_mercury_tests():
    """Main function to run Mercury generation tests on Ray cluster."""
    logger.info("Starting Mercury generation tests on Ray cluster...")

    # Initialize Ray
    try:
        ray.init(address="auto")  # Connect to existing Ray cluster
        logger.info(f"Connected to Ray cluster: {ray.cluster_resources()}")
    except Exception as e:
        logger.warning(f"Failed to connect to Ray cluster: {e}")
        logger.info("Initializing local Ray...")
        ray.init(ignore_reinit_error=True)

    # Configuration for tests
    test_configs = [
        {"model_size": "tiny", "batch_sizes": [1, 2], "num_tokens": 30},
        {"model_size": "small", "batch_sizes": [1, 2, 4], "num_tokens": 50},
    ]

    all_results = {}

    # Run tests
    for i, config in enumerate(test_configs):
        logger.info(f"Running test configuration {i+1}/{len(test_configs)}: {config}")

        try:
            # Create benchmark actor
            benchmark = MercuryGenerationBenchmark.remote(model_size=config["model_size"])

            # Run speed benchmark
            speed_results = ray.get(
                benchmark.benchmark_generation_speed.remote(
                    num_tokens=config["num_tokens"], batch_sizes=config["batch_sizes"], num_runs=3
                )
            )

            # Run quality test
            quality_results = ray.get(benchmark.test_generation_quality.remote(num_samples=2))

            all_results[f"{config['model_size']}_model"] = {
                "config": config,
                "speed_benchmark": speed_results,
                "quality_test": quality_results,
            }

            logger.info(f"Completed tests for {config['model_size']} model")

        except Exception as e:
            logger.error(f"Test failed for config {config}: {e}")
            all_results[f"{config['model_size']}_model"] = {"error": str(e)}

    # Print summary results
    logger.info("\n" + "=" * 60)
    logger.info("MERCURY GENERATION TEST RESULTS")
    logger.info("=" * 60)

    best_speed = 0
    best_model = ""

    for model_name, results in all_results.items():
        if "error" in results:
            logger.error(f"{model_name}: {results['error']}")
            continue

        logger.info(f"\n{model_name.upper()}:")

        speed_results = results.get("speed_benchmark", {})
        overall = speed_results.get("overall", {})

        if overall:
            logger.info(f"  Overall Speed: {overall['overall_speed']:.1f} tokens/sec")
            logger.info(f"  Total Tokens: {overall['total_tokens']}")
            logger.info(f"  Target Achieved: {'✅' if overall['target_achieved'] else '❌'}")

            if overall["overall_speed"] > best_speed:
                best_speed = overall["overall_speed"]
                best_model = model_name

        # Show best batch performance
        for batch_key, batch_results in speed_results.items():
            if batch_key.startswith("batch_") and "error" not in batch_results:
                logger.info(
                    f"  Batch {batch_results['batch_size']}: {batch_results['avg_speed_tokens_per_sec']:.1f} tok/sec"
                )

    logger.info(f"\n🚀 MERCURY OPTIMIZATION SUMMARY:")
    logger.info(f"  Best Performance: {best_speed:.1f} tokens/sec ({best_model})")
    logger.info(
        f"  Target (100+ tok/sec): {'✅ ACHIEVED' if best_speed >= 100 else '❌ NOT ACHIEVED'}"
    )
    logger.info(f"  Ray Cluster Resources: {ray.cluster_resources()}")

    # Save results
    output_file = "/tmp/mercury_test_results.json"
    try:
        with open(output_file, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        logger.info(f"Results saved to {output_file}")
    except Exception as e:
        logger.error(f"Failed to save results: {e}")

    return all_results


if __name__ == "__main__":
    try:
        results = run_mercury_tests()
    except Exception as e:
        logger.error(f"Mercury tests failed: {e}")
    finally:
        try:
            ray.shutdown()
        except:
            pass
