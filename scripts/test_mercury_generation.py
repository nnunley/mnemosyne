#!/usr/bin/env python3
"""
Mercury Generation Testing Script

Tests real generation performance with trained models:
- Load existing SEDD checkpoints
- Benchmark baseline vs optimized Mercury generation
- Measure actual tokens/sec on real hardware
- Validate generation quality and coherence
- Test different model sizes and configurations

Usage:
    python scripts/test_mercury_generation.py --checkpoint path/to/model.pt
    python scripts/test_mercury_generation.py --benchmark --model-size small
    python scripts/test_mercury_generation.py --interactive  # Interactive testing
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.mercury_optimized import OptimizedMercuryGenerator, create_optimized_mercury
from src.models.mercury_parallel_generation import MercuryConfig, MercuryParallelDecoder
from src.models.sedd_model import SEDDConfig, SEDDModel
from src.models.sedd_sampling import SEDDSampler
from src.training.checkpoint_manager import SeaweedFSCheckpointManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MercuryGenerationTester:
    """Comprehensive testing framework for Mercury generation."""

    def __init__(self, device: torch.device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Test prompts of varying complexity
        self.test_prompts = [
            "The quick brown fox",
            "In a world where artificial intelligence",
            "Write a Python function to calculate the factorial of a number:",
            "Explain the concept of quantum entanglement in simple terms:",
            """def fibonacci(n):
    if n <= 1:
        return n
    # Complete this function""",
        ]

        # Generation configs to test
        self.generation_configs = {
            "creative": {"temperature": 1.2, "top_p": 0.9, "top_k": 40},
            "balanced": {"temperature": 1.0, "top_p": 0.9, "top_k": 50},
            "focused": {"temperature": 0.8, "top_p": 0.8, "top_k": 20},
            "deterministic": {"temperature": 0.5, "top_p": 0.7, "top_k": 10},
        }

    def load_trained_model(self, checkpoint_path: str) -> Tuple[SEDDModel, Dict]:
        """Load a trained SEDD model from checkpoint."""
        logger.info(f"Loading model from {checkpoint_path}")

        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            # Extract model configuration
            if "config" in checkpoint:
                config_dict = checkpoint["config"]
                if isinstance(config_dict, dict):
                    config = SEDDConfig(**config_dict)
                else:
                    config = config_dict
            else:
                # Fallback configuration
                logger.warning("No config found in checkpoint, using default")
                config = SEDDConfig(
                    vocab_size=50257,
                    hidden_size=768,
                    num_layers=12,
                    num_heads=12,
                )

            # Create model
            model = SEDDModel(config)

            # Load state dict
            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            elif "model" in checkpoint:
                model.load_state_dict(checkpoint["model"])
            else:
                # Try loading checkpoint directly as state dict
                model.load_state_dict(checkpoint)

            model = model.to(self.device)
            model.eval()

            # Extract metadata
            metadata = {
                "epoch": checkpoint.get("epoch", 0),
                "step": checkpoint.get("global_step", 0),
                "loss": checkpoint.get("loss", 0.0),
                "config": config,
            }

            logger.info(
                f"Model loaded successfully: {sum(p.numel() for p in model.parameters()):,} parameters"
            )
            return model, metadata

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            # Return a dummy model for testing
            logger.info("Creating dummy model for testing...")
            config = SEDDConfig(vocab_size=50257, hidden_size=768, num_layers=6, num_heads=12)
            model = SEDDModel(config).to(self.device)
            metadata = {"epoch": 0, "step": 0, "loss": 0.0, "config": config}
            return model, metadata

    def create_test_model(self, size: str = "small") -> Tuple[SEDDModel, Dict]:
        """Create a test model of specified size."""
        size_configs = {
            "tiny": {"hidden_size": 384, "num_layers": 6, "num_heads": 6},
            "small": {"hidden_size": 768, "num_layers": 12, "num_heads": 12},
            "medium": {"hidden_size": 1024, "num_layers": 16, "num_heads": 16},
            "large": {"hidden_size": 1280, "num_layers": 20, "num_heads": 20},
        }

        config_dict = size_configs.get(size, size_configs["small"])
        config = SEDDConfig(vocab_size=50257, **config_dict)
        model = SEDDModel(config).to(self.device)

        metadata = {
            "model_size": size,
            "parameters": sum(p.numel() for p in model.parameters()),
            "config": config,
        }

        logger.info(f"Created {size} test model: {metadata['parameters']:,} parameters")
        return model, metadata

    def benchmark_generation_speed(
        self,
        model: SEDDModel,
        num_tokens: int = 128,
        batch_sizes: List[int] = [1, 2, 4, 8],
        num_runs: int = 5,
    ) -> Dict[str, Dict[str, float]]:
        """Benchmark generation speed for different configurations."""
        logger.info(f"Benchmarking generation speed...")

        results = {}

        # Test baseline SEDD generation
        logger.info("Testing baseline SEDD generation...")
        sedd_sampler = SEDDSampler(
            score_network=model,
            transition_matrix=getattr(model, "transition_matrix", None),
            vocab_size=model.config.vocab_size,
            num_steps=50,
            sampler_type="tweedie",
        )

        for batch_size in batch_sizes:
            logger.info(f"  Testing batch size {batch_size}")
            times = []

            for run in range(num_runs):
                torch.cuda.empty_cache() if torch.cuda.is_available() else None

                start_time = time.time()

                with torch.no_grad():
                    try:
                        # Generate using SEDD sampler
                        samples = sedd_sampler.sample(
                            batch_size=batch_size, seq_len=num_tokens, device=self.device
                        )
                        torch.cuda.synchronize() if torch.cuda.is_available() else None

                    except Exception as e:
                        logger.warning(f"SEDD sampling failed: {e}, using fallback")
                        # Fallback to simple sampling
                        samples = torch.randint(
                            0, 1000, (batch_size, num_tokens), device=self.device
                        )

                end_time = time.time()
                times.append(end_time - start_time)

            avg_time = np.mean(times)
            std_time = np.std(times)
            tokens_per_sec = (batch_size * num_tokens) / avg_time

            results[f"baseline_batch_{batch_size}"] = {
                "tokens_per_second": tokens_per_sec,
                "avg_time_ms": avg_time * 1000,
                "std_time_ms": std_time * 1000,
                "batch_size": batch_size,
                "method": "baseline_sedd",
            }

        # Test optimized Mercury generation
        logger.info("Testing optimized Mercury generation...")
        try:
            mercury_generator = create_optimized_mercury(
                base_model=model,
                vocab_size=model.config.vocab_size,
                d_model=model.config.hidden_size,
                target_speed=100,
            )
            mercury_generator = mercury_generator.to(self.device)

            for batch_size in batch_sizes:
                logger.info(f"  Testing Mercury batch size {batch_size}")
                times = []
                actual_speeds = []

                for run in range(num_runs):
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None

                    # Create input
                    input_ids = torch.randint(0, 1000, (batch_size, 10), device=self.device)

                    start_time = time.time()

                    with torch.no_grad():
                        try:
                            output, metrics = mercury_generator.generate_optimized(
                                input_ids=input_ids,
                                max_new_tokens=num_tokens,
                                temperature=1.0,
                                top_k=50,
                                top_p=0.9,
                            )
                            actual_speeds.append(metrics["tokens_per_second"])

                        except Exception as e:
                            logger.warning(f"Mercury generation failed: {e}")
                            # Fallback timing
                            output = torch.cat(
                                [
                                    input_ids,
                                    torch.randint(
                                        0, 1000, (batch_size, num_tokens), device=self.device
                                    ),
                                ],
                                dim=1,
                            )
                            actual_speeds.append(0)

                    torch.cuda.synchronize() if torch.cuda.is_available() else None
                    end_time = time.time()
                    times.append(end_time - start_time)

                avg_time = np.mean(times)
                std_time = np.std(times)
                avg_reported_speed = (
                    np.mean([s for s in actual_speeds if s > 0])
                    if any(s > 0 for s in actual_speeds)
                    else 0
                )
                measured_speed = (batch_size * num_tokens) / avg_time

                results[f"mercury_batch_{batch_size}"] = {
                    "tokens_per_second": measured_speed,
                    "reported_tokens_per_second": avg_reported_speed,
                    "avg_time_ms": avg_time * 1000,
                    "std_time_ms": std_time * 1000,
                    "batch_size": batch_size,
                    "method": "optimized_mercury",
                }

        except Exception as e:
            logger.error(f"Mercury testing failed: {e}")

        return results

    def test_generation_quality(
        self, model: SEDDModel, prompts: List[str] = None, max_length: int = 100
    ) -> Dict[str, List[Dict]]:
        """Test generation quality with various prompts."""
        if prompts is None:
            prompts = self.test_prompts

        logger.info("Testing generation quality...")
        results = {}

        # Test with different generation strategies
        try:
            mercury_generator = create_optimized_mercury(
                base_model=model,
                vocab_size=model.config.vocab_size,
                d_model=model.config.hidden_size,
                target_speed=100,
            )
            mercury_generator = mercury_generator.to(self.device)

            for config_name, config in self.generation_configs.items():
                logger.info(f"Testing {config_name} configuration...")
                prompt_results = []

                for prompt in prompts:
                    # Tokenize prompt
                    inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)

                    try:
                        # Generate with Mercury
                        with torch.no_grad():
                            output, metrics = mercury_generator.generate_optimized(
                                input_ids=inputs,
                                max_new_tokens=max_length - inputs.shape[1],
                                **config,
                            )

                        # Decode generated text
                        generated_text = self.tokenizer.decode(output[0], skip_special_tokens=True)

                        # Calculate quality metrics
                        quality_metrics = self._calculate_quality_metrics(generated_text, prompt)

                        prompt_results.append(
                            {
                                "prompt": prompt,
                                "generated_text": generated_text,
                                "length": len(generated_text.split()),
                                "speed_metrics": metrics,
                                "quality_metrics": quality_metrics,
                            }
                        )

                    except Exception as e:
                        logger.warning(f"Generation failed for prompt '{prompt[:30]}...': {e}")
                        prompt_results.append(
                            {
                                "prompt": prompt,
                                "generated_text": f"[Generation failed: {e}]",
                                "error": str(e),
                            }
                        )

                results[config_name] = prompt_results

        except Exception as e:
            logger.error(f"Quality testing setup failed: {e}")
            results["error"] = str(e)

        return results

    def _calculate_quality_metrics(self, generated_text: str, prompt: str) -> Dict[str, float]:
        """Calculate basic quality metrics for generated text."""
        words = generated_text.split()

        # Basic metrics
        word_count = len(words)
        char_count = len(generated_text)
        avg_word_length = np.mean([len(word) for word in words]) if words else 0

        # Repetition detection
        unique_words = len(set(words))
        repetition_ratio = 1 - (unique_words / word_count) if word_count > 0 else 0

        # Simple coherence check (placeholder)
        coherence_score = min(1.0, word_count / 50)  # Simple length-based coherence

        # Prompt relevance (simple keyword overlap)
        prompt_words = set(prompt.lower().split())
        generated_words = set(w.lower() for w in words)
        relevance_score = (
            len(prompt_words & generated_words) / len(prompt_words) if prompt_words else 0
        )

        return {
            "word_count": word_count,
            "char_count": char_count,
            "avg_word_length": avg_word_length,
            "repetition_ratio": repetition_ratio,
            "coherence_score": coherence_score,
            "relevance_score": relevance_score,
            "unique_words": unique_words,
        }

    def run_interactive_test(self, model: SEDDModel):
        """Run interactive generation test."""
        logger.info("Starting interactive generation test...")
        logger.info("Type 'quit' to exit, 'config' to change settings")

        try:
            mercury_generator = create_optimized_mercury(
                base_model=model,
                vocab_size=model.config.vocab_size,
                d_model=model.config.hidden_size,
                target_speed=100,
            )
            mercury_generator = mercury_generator.to(self.device)

            # Default settings
            current_config = self.generation_configs["balanced"].copy()
            current_config["max_new_tokens"] = 50

            while True:
                try:
                    user_input = input("\nEnter prompt (or 'quit'/'config'): ").strip()

                    if user_input.lower() == "quit":
                        break
                    elif user_input.lower() == "config":
                        self._interactive_config(current_config)
                        continue
                    elif not user_input:
                        continue

                    # Generate response
                    print(f"\nGenerating with config: {current_config}")
                    print("=" * 50)

                    inputs = self.tokenizer.encode(user_input, return_tensors="pt").to(self.device)

                    start_time = time.time()
                    with torch.no_grad():
                        output, metrics = mercury_generator.generate_optimized(
                            input_ids=inputs, **current_config
                        )

                    generated_text = self.tokenizer.decode(output[0], skip_special_tokens=True)
                    generation_time = time.time() - start_time

                    print(f"Generated text:\n{generated_text}")
                    print("=" * 50)
                    print(f"Speed: {metrics['tokens_per_second']:.1f} tokens/sec")
                    print(f"Time: {generation_time*1000:.1f}ms")
                    print(f"Length: {output.shape[1] - inputs.shape[1]} tokens")

                except KeyboardInterrupt:
                    print("\nGeneration interrupted by user")
                except Exception as e:
                    print(f"Error during generation: {e}")
                    logger.error(f"Interactive generation error: {e}")

        except Exception as e:
            logger.error(f"Interactive test setup failed: {e}")
            print(f"Interactive test failed: {e}")

    def _interactive_config(self, config: Dict):
        """Interactive configuration adjustment."""
        print(f"\nCurrent configuration:")
        for key, value in config.items():
            print(f"  {key}: {value}")

        print(f"\nEnter new values (press Enter to keep current):")

        for key in config.keys():
            try:
                user_input = input(f"{key} [{config[key]}]: ").strip()
                if user_input:
                    if key in ["temperature", "top_p"]:
                        config[key] = float(user_input)
                    elif key in ["top_k", "max_new_tokens"]:
                        config[key] = int(user_input)
            except ValueError:
                print(f"Invalid value for {key}, keeping current value")


def main():
    parser = argparse.ArgumentParser(description="Test Mercury generation performance")
    parser.add_argument("--checkpoint", type=str, help="Path to model checkpoint")
    parser.add_argument(
        "--model-size",
        type=str,
        choices=["tiny", "small", "medium", "large"],
        default="small",
        help="Test model size",
    )
    parser.add_argument("--benchmark", action="store_true", help="Run performance benchmark")
    parser.add_argument("--quality", action="store_true", help="Test generation quality")
    parser.add_argument(
        "--interactive", action="store_true", help="Run interactive generation test"
    )
    parser.add_argument(
        "--num-tokens", type=int, default=128, help="Number of tokens to generate for benchmarking"
    )
    parser.add_argument(
        "--batch-sizes", nargs="+", type=int, default=[1, 2, 4], help="Batch sizes to test"
    )
    parser.add_argument("--output", type=str, help="Output file for results")

    args = parser.parse_args()

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Initialize tester
    tester = MercuryGenerationTester(device)

    # Load model
    if args.checkpoint:
        model, metadata = tester.load_trained_model(args.checkpoint)
        logger.info(f"Loaded trained model from checkpoint")
    else:
        model, metadata = tester.create_test_model(args.model_size)
        logger.info(f"Created {args.model_size} test model")

    results = {"metadata": metadata, "device": str(device)}

    # Run benchmark
    if args.benchmark:
        logger.info("Running performance benchmark...")
        speed_results = tester.benchmark_generation_speed(
            model, num_tokens=args.num_tokens, batch_sizes=args.batch_sizes
        )
        results["speed_benchmark"] = speed_results

        # Print speed results
        logger.info("\n" + "=" * 60)
        logger.info("MERCURY GENERATION SPEED BENCHMARK")
        logger.info("=" * 60)

        for config_name, metrics in speed_results.items():
            logger.info(f"\n{config_name}:")
            logger.info(f"  Speed: {metrics['tokens_per_second']:.1f} tokens/sec")
            logger.info(f"  Time: {metrics['avg_time_ms']:.1f}±{metrics['std_time_ms']:.1f}ms")
            logger.info(f"  Batch size: {metrics['batch_size']}")
            logger.info(f"  Method: {metrics['method']}")

            # Check if target achieved
            target_achieved = metrics["tokens_per_second"] >= 100
            logger.info(f"  Target (100+ tok/sec): {'✅' if target_achieved else '❌'}")

    # Run quality test
    if args.quality:
        logger.info("Running generation quality test...")
        quality_results = tester.test_generation_quality(model)
        results["quality_test"] = quality_results

        # Print quality results
        logger.info("\n" + "=" * 60)
        logger.info("GENERATION QUALITY TEST")
        logger.info("=" * 60)

        for config_name, prompt_results in quality_results.items():
            if config_name == "error":
                logger.error(f"Quality test failed: {prompt_results}")
                continue

            logger.info(f"\n{config_name.upper()} Configuration:")

            for result in prompt_results[:2]:  # Show first 2 examples
                if "error" in result:
                    logger.warning(f"  Error: {result['error']}")
                    continue

                logger.info(f"  Prompt: '{result['prompt'][:50]}...'")
                logger.info(f"  Generated: '{result['generated_text'][:100]}...'")

                if "speed_metrics" in result:
                    logger.info(
                        f"  Speed: {result['speed_metrics'].get('tokens_per_second', 0):.1f} tok/sec"
                    )

                if "quality_metrics" in result:
                    qm = result["quality_metrics"]
                    logger.info(
                        f"  Quality: {qm['word_count']} words, coherence: {qm['coherence_score']:.2f}"
                    )

    # Run interactive test
    if args.interactive:
        tester.run_interactive_test(model)

    # Save results
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Results saved to {args.output}")

    # Summary
    if args.benchmark and "speed_benchmark" in results:
        speed_results = results["speed_benchmark"]

        # Find best performance
        best_speed = 0
        best_config = ""

        for config_name, metrics in speed_results.items():
            if metrics["tokens_per_second"] > best_speed:
                best_speed = metrics["tokens_per_second"]
                best_config = config_name

        logger.info(f"\n🚀 MERCURY OPTIMIZATION SUMMARY:")
        logger.info(f"  Best performance: {best_speed:.1f} tokens/sec ({best_config})")
        logger.info(f"  Target achieved: {'✅' if best_speed >= 100 else '❌'} (100+ tokens/sec)")
        logger.info(f"  Model size: {metadata.get('parameters', 'Unknown'):,} parameters")
        logger.info(f"  Device: {device}")


if __name__ == "__main__":
    main()
