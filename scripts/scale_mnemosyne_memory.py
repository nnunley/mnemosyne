#!/usr/bin/env python3
"""
Mnemosyne Memory Scaling Script

Upgrades existing Mnemosyne memory from 100K to 1.5M+ token capacity with:
- Advanced compression (8x reduction)
- Hierarchical indexing for fast retrieval
- Adaptive thresholding
- Smart consolidation strategies

Usage:
    python scripts/scale_mnemosyne_memory.py --config configs/mnemosyne_scaled.yaml
    python scripts/scale_mnemosyne_memory.py --benchmark  # Performance benchmark
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from transformers import AutoTokenizer

from src.data.exercism_dataset import ExercismDataset
from src.models.mnemosyne_memory_integrated import IntegratedTitansConfig, MnemosyneMemoryLayer
from src.models.mnemosyne_memory_scaled import ScaledMnemosyneConfig, ScaledMnemosyneMemoryLayer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MnemosyneMemoryUpgrader:
    """Handles upgrading from legacy to scaled Mnemosyne memory."""

    def __init__(self):
        pass

    def create_scaled_config(self, legacy_config: Dict) -> ScaledMnemosyneConfig:
        """Convert legacy config to scaled config with optimizations."""
        scaled_config = ScaledMnemosyneConfig(
            # Scale up capacity
            memory_capacity=legacy_config.get("memory_capacity", 100000) * 15,  # 100K -> 1.5M
            memory_dim=legacy_config.get("memory_dim", 768),
            memory_heads=legacy_config.get("memory_heads", 8),
            # Enable all optimizations
            use_hierarchical_memory=True,
            use_advanced_compression=True,
            quantization_bits=8,
            pca_components=256,
            use_product_quantization=True,
            # Smart retrieval
            coarse_retrieval_k=100,
            fine_retrieval_k=20,
            use_approximate_search=True,
            # Adaptive memory management
            adaptive_threshold=True,
            consolidation_strategy="hierarchical",
            batch_memory_updates=True,
            # Test-time learning
            enable_test_time_learning=legacy_config.get("enable_test_time_learning", True),
            test_time_lr=legacy_config.get("test_time_lr", 0.005),
        )

        logger.info(
            f"Scaling memory: {legacy_config.get('memory_capacity', 100000):,} -> {scaled_config.memory_capacity:,}"
        )

        return scaled_config

    def migrate_memory_state(
        self, legacy_layer: MnemosyneMemoryLayer, scaled_layer: ScaledMnemosyneMemoryLayer
    ):
        """Migrate memory state from legacy to scaled layer."""
        legacy_bank = legacy_layer.memory_bank
        scaled_bank = scaled_layer.memory_bank

        # Extract existing memories
        if len(legacy_bank.memory_keys) > 0:
            logger.info(f"Migrating {len(legacy_bank.memory_keys)} existing memories...")

            # Migrate each memory with its metadata
            for i in range(len(legacy_bank.memory_keys)):
                key = legacy_bank.memory_keys[i]
                value = legacy_bank.memory_values[i]
                importance = legacy_bank.memory_importance[i].item()

                # Add to scaled memory bank
                scaled_bank.add_memory(key, value, importance)

            # Flush any pending updates
            if hasattr(scaled_bank, "pending_updates") and scaled_bank.pending_updates:
                scaled_bank._flush_pending_updates()

            logger.info(
                f"Migration complete. Scaled memory now has {scaled_bank.num_memories} memories."
            )
        else:
            logger.info("No existing memories to migrate.")

    def benchmark_memory_performance(
        self, configs: List[Dict], test_sequences: torch.Tensor, num_queries: int = 100
    ) -> Dict[str, Dict[str, float]]:
        """Benchmark memory performance across different configurations."""
        results = {}

        for config_name, config_dict in configs:
            logger.info(f"Benchmarking {config_name}...")

            # Create appropriate memory layer
            if "scaled" in config_name.lower():
                config = ScaledMnemosyneConfig(**config_dict)
                memory_layer = ScaledMnemosyneMemoryLayer(config)
            else:
                config = IntegratedTitansConfig(**config_dict)
                memory_layer = MnemosyneMemoryLayer(config)

            # Warm up memory with some data
            warmup_size = min(1000, test_sequences.shape[0])
            with torch.no_grad():
                for i in range(0, warmup_size, 32):
                    batch = test_sequences[i : i + 32]
                    memory_layer(batch, training=True)

            # Benchmark queries
            query_times = []
            memory_hits = []

            with torch.no_grad():
                for i in range(num_queries):
                    # Random query
                    query_batch = test_sequences[i % len(test_sequences)].unsqueeze(0)

                    start_time = time.time()
                    output = memory_layer(query_batch, training=False, return_memory_info=True)
                    query_time = time.time() - start_time

                    query_times.append(query_time * 1000)  # Convert to ms

                    # Check if memory was actually retrieved
                    if "memory_info" in output:
                        attention_weights = output["memory_info"].get(
                            "attention_weights", torch.zeros(1)
                        )
                        memory_hit = (attention_weights.sum() > 0.1).item()
                        memory_hits.append(memory_hit)

            # Calculate metrics
            avg_query_time = sum(query_times) / len(query_times)
            memory_hit_rate = sum(memory_hits) / len(memory_hits) if memory_hits else 0

            # Get memory stats
            if hasattr(memory_layer, "memory_bank") and hasattr(
                memory_layer.memory_bank, "get_memory_stats"
            ):
                memory_stats = memory_layer.memory_bank.get_memory_stats()
            else:
                memory_stats = {"num_memories": 0, "capacity_usage": 0}

            results[config_name] = {
                "avg_query_time_ms": avg_query_time,
                "memory_hit_rate": memory_hit_rate,
                "num_memories": memory_stats.get("num_memories", 0),
                "capacity_usage": memory_stats.get("capacity_usage", 0),
                "memory_capacity": getattr(config, "memory_capacity", 0),
            }

        return results


def main():
    parser = argparse.ArgumentParser(description="Scale Mnemosyne memory to 1M+ tokens")
    parser.add_argument("--config", type=str, help="Path to Mnemosyne configuration file")
    parser.add_argument("--legacy-config", type=str, help="Path to legacy configuration file")
    parser.add_argument("--benchmark", action="store_true", help="Run performance benchmark")
    parser.add_argument(
        "--migrate", action="store_true", help="Migrate from legacy to scaled memory"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="configs/mnemosyne_scaled.yaml",
        help="Output configuration file",
    )

    args = parser.parse_args()

    upgrader = MnemosyneMemoryUpgrader()

    if args.benchmark:
        logger.info("Running Mnemosyne memory scaling benchmark...")

        # Load test data
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        dataset = ExercismDataset(
            data_path="data/exercism_v2", tokenizer=tokenizer, max_length=256, split="validation"
        )

        # Get test sequences
        dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)
        test_batch = next(iter(dataloader))
        test_sequences = test_batch["input_ids"][:100]  # Use 100 sequences

        # Define configurations to benchmark
        configs = [
            (
                "Legacy_100K",
                {
                    "memory_capacity": 100000,
                    "memory_dim": 768,
                    "enable_test_time_learning": True,
                    "use_compressed_memory": False,
                },
            ),
            (
                "Scaled_1M_Basic",
                {
                    "memory_capacity": 1000000,
                    "memory_dim": 768,
                    "use_advanced_compression": False,
                    "use_hierarchical_memory": False,
                },
            ),
            (
                "Scaled_1.5M_Optimized",
                {
                    "memory_capacity": 1500000,
                    "memory_dim": 768,
                    "use_advanced_compression": True,
                    "use_hierarchical_memory": True,
                    "quantization_bits": 8,
                    "pca_components": 256,
                    "use_product_quantization": True,
                },
            ),
        ]

        # Run benchmark
        results = upgrader.benchmark_memory_performance(configs, test_sequences, num_queries=50)

        # Print results
        logger.info("\n" + "=" * 60)
        logger.info("MNEMOSYNE MEMORY SCALING BENCHMARK")
        logger.info("=" * 60)

        for config_name, metrics in results.items():
            logger.info(f"\n{config_name}:")
            logger.info(f"  Memory Capacity: {metrics['memory_capacity']:,}")
            logger.info(f"  Memories Stored: {metrics['num_memories']:,}")
            logger.info(f"  Capacity Usage: {metrics['capacity_usage']:.1%}")
            logger.info(f"  Avg Query Time: {metrics['avg_query_time_ms']:.2f}ms")
            logger.info(f"  Memory Hit Rate: {metrics['memory_hit_rate']:.1%}")

        # Calculate improvements
        if len(results) >= 2:
            baseline = list(results.values())[0]
            optimized = list(results.values())[-1]

            capacity_improvement = optimized["memory_capacity"] / baseline["memory_capacity"]
            speed_improvement = baseline["avg_query_time_ms"] / optimized["avg_query_time_ms"]

            logger.info(f"\n📊 SCALING IMPROVEMENTS:")
            logger.info(f"  Capacity Scale-up: {capacity_improvement:.1f}x")
            logger.info(f"  Query Speed: {speed_improvement:.1f}x faster")
            logger.info(
                f"  Target Achievement: {'✅' if optimized['memory_capacity'] >= 1000000 else '❌'} 1M+ tokens"
            )

    elif args.migrate and args.legacy_config:
        logger.info("Migrating from legacy to scaled Mnemosyne memory...")

        # Load legacy configuration
        with open(args.legacy_config) as f:
            legacy_config_dict = yaml.safe_load(f)

        legacy_config = IntegratedTitansConfig(**legacy_config_dict.get("memory", {}))
        scaled_config = upgrader.create_scaled_config(legacy_config_dict.get("memory", {}))

        # Create memory layers
        legacy_layer = MnemosyneMemoryLayer(legacy_config)
        scaled_layer = ScaledMnemosyneMemoryLayer(scaled_config)

        # Migrate state (if there's an existing checkpoint)
        # upgrader.migrate_memory_state(legacy_layer, scaled_layer)

        # Save scaled configuration
        scaled_config_dict = {
            "memory": {
                "memory_capacity": scaled_config.memory_capacity,
                "memory_dim": scaled_config.memory_dim,
                "memory_heads": scaled_config.memory_heads,
                "use_hierarchical_memory": scaled_config.use_hierarchical_memory,
                "use_advanced_compression": scaled_config.use_advanced_compression,
                "quantization_bits": scaled_config.quantization_bits,
                "pca_components": scaled_config.pca_components,
                "use_product_quantization": scaled_config.use_product_quantization,
                "coarse_retrieval_k": scaled_config.coarse_retrieval_k,
                "fine_retrieval_k": scaled_config.fine_retrieval_k,
                "adaptive_threshold": scaled_config.adaptive_threshold,
                "enable_test_time_learning": scaled_config.enable_test_time_learning,
            }
        }

        with open(args.output, "w") as f:
            yaml.dump(scaled_config_dict, f, default_flow_style=False, indent=2)

        logger.info(f"Scaled configuration saved to {args.output}")

    else:
        # Create default scaled configuration
        logger.info("Creating default scaled Mnemosyne configuration...")

        default_config = ScaledMnemosyneConfig(
            memory_capacity=1500000,  # 1.5M capacity
            memory_dim=768,
            use_advanced_compression=True,
            use_hierarchical_memory=True,
            adaptive_threshold=True,
        )

        config_dict = {
            "memory": {
                "memory_capacity": default_config.memory_capacity,
                "memory_dim": default_config.memory_dim,
                "memory_heads": default_config.memory_heads,
                "use_hierarchical_memory": default_config.use_hierarchical_memory,
                "use_advanced_compression": default_config.use_advanced_compression,
                "quantization_bits": default_config.quantization_bits,
                "pca_components": default_config.pca_components,
                "use_product_quantization": default_config.use_product_quantization,
                "coarse_retrieval_k": default_config.coarse_retrieval_k,
                "fine_retrieval_k": default_config.fine_retrieval_k,
                "adaptive_threshold": default_config.adaptive_threshold,
                "enable_test_time_learning": default_config.enable_test_time_learning,
            },
            "training": {
                "batch_size": 16,
                "learning_rate": 1e-4,
                "num_epochs": 10,
                "memory_update_frequency": 10,
            },
        }

        with open(args.output, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)

        logger.info(f"Default scaled configuration saved to {args.output}")

        # Print memory usage estimation
        if default_config.use_product_quantization:
            bytes_per_vector = default_config.pq_subvectors
        else:
            bytes_per_vector = default_config.pca_components

        total_memory_gb = (default_config.memory_capacity * bytes_per_vector * 2) / (1024**3)

        logger.info(f"\n📋 SCALED MEMORY SPECIFICATIONS:")
        logger.info(f"  Capacity: {default_config.memory_capacity:,} vectors")
        logger.info(f"  Estimated RAM usage: {total_memory_gb:.2f} GB")
        logger.info(f"  Compression ratio: {768 * 4 / bytes_per_vector:.1f}x")
        logger.info(f"  Target context: 1-2M tokens")
        logger.info(f"  Configuration: {args.output}")


if __name__ == "__main__":
    main()
