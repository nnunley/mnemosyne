#!/usr/bin/env python3
"""
Comprehensive evaluation script for Mnemosyne model.
Measures perplexity, generation quality, speed, and special capabilities.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import Levenshtein
from datasets import load_dataset

# Metrics
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer
from transformers import AutoTokenizer

from src.config.hyperparameters import MnemosyneHyperparameters
from src.models.mnemosyne_model import MnemosyneWithDiffusion


class MnemosyneEvaluator:
    """Comprehensive evaluation suite for Mnemosyne."""

    def __init__(self, model_path: str, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.load_model(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Initialize metrics
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )
        self.smoothing = SmoothingFunction().method1

    def load_model(self, model_path: str):
        """Load model from checkpoint."""
        print(f"📥 Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)

        # Reconstruct hyperparameters
        if "config" in checkpoint:
            config = checkpoint["config"]
            hyperparams = MnemosyneHyperparameters(**config)
        else:
            hyperparams = MnemosyneHyperparameters.from_dict(checkpoint["hyperparams"])

        # Create and load model
        self.model = MnemosyneWithDiffusion(hyperparams).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        print(f"✅ Model loaded successfully")
        print(f"📊 Model size: {sum(p.numel() for p in self.model.parameters()):,} parameters")

    def evaluate_perplexity(
        self, dataset_name: str = "wikitext", split: str = "test", max_samples: int = 1000
    ) -> Dict:
        """Evaluate perplexity on a dataset."""
        print(f"\n📊 Evaluating perplexity on {dataset_name} ({split})...")

        # Load dataset
        if dataset_name == "wikitext":
            dataset = load_dataset("wikitext", "wikitext-103-v1", split=split)
            text_key = "text"
        elif dataset_name == "lambada":
            dataset = load_dataset("lambada", split=split)
            text_key = "text"
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        # Evaluate
        total_loss = 0
        total_tokens = 0

        with torch.no_grad():
            for idx, example in enumerate(tqdm(dataset, total=min(len(dataset), max_samples))):
                if idx >= max_samples:
                    break

                text = example[text_key]
                if not text.strip():
                    continue

                # Tokenize
                inputs = self.tokenizer(
                    text, return_tensors="pt", truncation=True, max_length=512, padding=True
                ).to(self.device)

                # Skip if too short
                if inputs["input_ids"].shape[1] < 10:
                    continue

                # Forward pass
                timesteps = torch.randint(
                    0, 1000, (inputs["input_ids"].shape[0],), device=self.device
                )

                outputs = self.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    timesteps=timesteps,
                    labels=inputs["input_ids"],
                )

                # Accumulate loss
                loss = outputs["loss"].item()
                num_tokens = inputs["attention_mask"].sum().item()

                total_loss += loss * num_tokens
                total_tokens += num_tokens

        # Calculate perplexity
        avg_loss = total_loss / max(total_tokens, 1)
        perplexity = np.exp(avg_loss)

        results = {
            "dataset": dataset_name,
            "split": split,
            "samples": min(idx + 1, max_samples),
            "tokens": total_tokens,
            "loss": avg_loss,
            "perplexity": perplexity,
        }

        print(f"✅ Perplexity: {perplexity:.2f}")
        return results

    def evaluate_generation_speed(
        self, prompt: str = "The future of AI is", seq_lengths: List[int] = [50, 100, 200]
    ) -> Dict:
        """Evaluate generation speed at different sequence lengths."""
        print(f"\n⚡ Evaluating generation speed...")

        results = {}

        for seq_len in seq_lengths:
            # Tokenize prompt
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

            # Warm up
            _ = self.model.generate(
                inputs["input_ids"], max_length=seq_len, num_inference_steps=10, temperature=0.8
            )

            # Time generation
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start_time = time.time()

            generated = self.model.generate(
                inputs["input_ids"],
                max_length=seq_len,
                num_inference_steps=50,  # More steps for better quality
                temperature=0.8,
            )

            torch.cuda.synchronize() if torch.cuda.is_available() else None
            end_time = time.time()

            # Calculate metrics
            generation_time = end_time - start_time
            tokens_generated = generated.shape[1] - inputs["input_ids"].shape[1]
            tokens_per_second = tokens_generated / generation_time

            results[seq_len] = {
                "sequence_length": seq_len,
                "generation_time": generation_time,
                "tokens_generated": tokens_generated,
                "tokens_per_second": tokens_per_second,
                "generated_text": self.tokenizer.decode(generated[0], skip_special_tokens=True),
            }

            print(f"  {seq_len} tokens: {tokens_per_second:.1f} tokens/sec")

        return results

    def evaluate_infilling(self, test_cases: Optional[List[Dict]] = None) -> Dict:
        """Evaluate infilling capabilities."""
        print(f"\n🔧 Evaluating infilling capabilities...")

        if test_cases is None:
            test_cases = [
                {"text": "The capital of [MASK] is Paris.", "expected": "France"},
                {
                    "text": "Machine [MASK] is a subset of artificial intelligence.",
                    "expected": "learning",
                },
                {
                    "text": "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci([MASK]) + fibonacci([MASK])",
                    "expected": ["n-1", "n-2"],
                },
            ]

        results = []

        for case in test_cases:
            # Replace [MASK] with model's mask token
            masked_text = case["text"]

            # Tokenize
            inputs = self.tokenizer(masked_text, return_tensors="pt").to(self.device)

            # Generate infilling
            with torch.no_grad():
                # Use the model's infilling capability
                infilled = self.model.infill(
                    inputs["input_ids"], attention_mask=inputs["attention_mask"]
                )

            # Decode result
            infilled_text = self.tokenizer.decode(infilled[0], skip_special_tokens=True)

            # Calculate accuracy
            if isinstance(case["expected"], list):
                accuracy = sum(exp in infilled_text for exp in case["expected"]) / len(
                    case["expected"]
                )
            else:
                accuracy = 1.0 if case["expected"] in infilled_text else 0.0

            results.append(
                {
                    "input": case["text"],
                    "expected": case["expected"],
                    "generated": infilled_text,
                    "accuracy": accuracy,
                }
            )

            print(f"  Input: {case['text'][:50]}...")
            print(f"  Accuracy: {accuracy:.0%}")

        overall_accuracy = np.mean([r["accuracy"] for r in results])
        print(f"\n✅ Overall infilling accuracy: {overall_accuracy:.1%}")

        return {"test_cases": results, "overall_accuracy": overall_accuracy}

    def evaluate_memory_coherence(self, context_sizes: List[int] = [512, 1024, 2048]) -> Dict:
        """Evaluate long-term memory coherence using Mnemosyne memory."""
        print(f"\n🧠 Evaluating memory coherence...")

        results = {}

        # Test story continuation
        story_prompt = """Chapter 1: The Discovery
        Dr. Sarah Chen made a groundbreaking discovery in her quantum physics lab.
        The device she created could manipulate probability fields.

        Chapter 2: The Test
        """

        for context_size in context_sizes:
            # Tokenize with extended context
            inputs = self.tokenizer(
                story_prompt, return_tensors="pt", max_length=context_size, truncation=True
            ).to(self.device)

            # Generate continuation
            generated = self.model.generate(
                inputs["input_ids"],
                max_length=context_size + 200,
                num_inference_steps=50,
                temperature=0.8,
                use_memory=True,  # Enable Mnemosyne memory
            )

            # Extract continuation
            continuation_ids = generated[0][inputs["input_ids"].shape[1] :]
            continuation = self.tokenizer.decode(continuation_ids, skip_special_tokens=True)

            # Check coherence metrics
            # 1. Named entity consistency
            entities = ["Dr. Sarah Chen", "quantum physics", "device", "probability fields"]
            entity_score = sum(
                1 for entity in entities if entity.lower() in continuation.lower()
            ) / len(entities)

            # 2. Topic consistency (rough measure)
            topic_words = [
                "quantum",
                "physics",
                "experiment",
                "discovery",
                "science",
                "lab",
                "device",
            ]
            topic_score = sum(1 for word in topic_words if word in continuation.lower()) / len(
                topic_words
            )

            results[context_size] = {
                "context_size": context_size,
                "continuation": continuation[:200] + "...",
                "entity_consistency": entity_score,
                "topic_consistency": topic_score,
                "overall_coherence": (entity_score + topic_score) / 2,
            }

            print(
                f"  Context {context_size}: Coherence = {results[context_size]['overall_coherence']:.1%}"
            )

        return results

    def evaluate_reasoning(self) -> Dict:
        """Evaluate neurosymbolic reasoning capabilities."""
        print(f"\n🤔 Evaluating reasoning capabilities...")

        reasoning_tasks = [
            {
                "type": "arithmetic",
                "prompt": "Calculate step by step: 23 + 47 = ",
                "expected_answer": "70",
            },
            {
                "type": "logical",
                "prompt": "If all birds can fly, and penguins are birds, then penguins can ",
                "expected_answer": "fly",
            },
            {
                "type": "code_reasoning",
                "prompt": "def add(a, b):\n    return a + b\n\nWhat is add(5, 3)? Answer: ",
                "expected_answer": "8",
            },
        ]

        results = []

        for task in reasoning_tasks:
            inputs = self.tokenizer(task["prompt"], return_tensors="pt").to(self.device)

            # Generate with reasoning enabled
            generated = self.model.generate(
                inputs["input_ids"],
                max_length=inputs["input_ids"].shape[1] + 50,
                num_inference_steps=50,
                temperature=0.1,  # Low temperature for deterministic reasoning
                use_reasoning=True,  # Enable neurosymbolic reasoning
            )

            # Extract answer
            answer_ids = generated[0][inputs["input_ids"].shape[1] :]
            answer = self.tokenizer.decode(answer_ids, skip_special_tokens=True).strip()

            # Check correctness
            correct = task["expected_answer"].lower() in answer.lower()

            results.append(
                {
                    "type": task["type"],
                    "prompt": task["prompt"],
                    "expected": task["expected_answer"],
                    "generated": answer,
                    "correct": correct,
                }
            )

            print(f"  {task['type']}: {'✓' if correct else '✗'}")

        accuracy = sum(r["correct"] for r in results) / len(results)
        print(f"\n✅ Reasoning accuracy: {accuracy:.1%}")

        return {"tasks": results, "overall_accuracy": accuracy}

    def run_full_evaluation(self, output_path: Optional[str] = None) -> Dict:
        """Run complete evaluation suite."""
        print("🚀 Running full Mnemosyne evaluation...")
        print("=" * 50)

        all_results = {
            "timestamp": datetime.now().isoformat(),
            "model_info": {
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "device": str(self.device),
            },
        }

        # 1. Perplexity evaluation
        all_results["perplexity"] = self.evaluate_perplexity(
            dataset_name="wikitext", max_samples=500
        )

        # 2. Generation speed
        all_results["generation_speed"] = self.evaluate_generation_speed()

        # 3. Infilling
        all_results["infilling"] = self.evaluate_infilling()

        # 4. Memory coherence
        all_results["memory_coherence"] = self.evaluate_memory_coherence()

        # 5. Reasoning
        if hasattr(self.model, "use_reasoning"):
            all_results["reasoning"] = self.evaluate_reasoning()

        # Save results
        if output_path:
            with open(output_path, "w") as f:
                json.dump(all_results, f, indent=2)
            print(f"\n📁 Results saved to: {output_path}")

        # Print summary
        print("\n" + "=" * 50)
        print("📊 EVALUATION SUMMARY")
        print("=" * 50)
        print(f"Perplexity: {all_results['perplexity']['perplexity']:.2f}")
        print(
            f"Generation Speed: {all_results['generation_speed'][100]['tokens_per_second']:.1f} tokens/sec"
        )
        print(f"Infilling Accuracy: {all_results['infilling']['overall_accuracy']:.1%}")

        avg_coherence = np.mean(
            [v["overall_coherence"] for v in all_results["memory_coherence"].values()]
        )
        print(f"Memory Coherence: {avg_coherence:.1%}")

        if "reasoning" in all_results:
            print(f"Reasoning Accuracy: {all_results['reasoning']['overall_accuracy']:.1%}")

        return all_results


def main():
    parser = argparse.ArgumentParser(description="Evaluate Mnemosyne model")
    parser.add_argument("model_path", type=str, help="Path to model checkpoint")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use (cuda/cpu)")
    parser.add_argument("--output", type=str, help="Output path for results JSON")
    parser.add_argument(
        "--quick", action="store_true", help="Run quick evaluation with fewer samples"
    )

    # Specific evaluations
    parser.add_argument("--perplexity-only", action="store_true", help="Only evaluate perplexity")
    parser.add_argument("--speed-only", action="store_true", help="Only evaluate generation speed")
    parser.add_argument("--infilling-only", action="store_true", help="Only evaluate infilling")

    args = parser.parse_args()

    # Create evaluator
    evaluator = MnemosyneEvaluator(args.model_path, args.device)

    # Run evaluation
    if args.perplexity_only:
        results = evaluator.evaluate_perplexity(max_samples=100 if args.quick else 1000)
        print(json.dumps(results, indent=2))
    elif args.speed_only:
        results = evaluator.evaluate_generation_speed()
        print(json.dumps(results, indent=2))
    elif args.infilling_only:
        results = evaluator.evaluate_infilling()
        print(json.dumps(results, indent=2))
    else:
        # Run full evaluation
        output_path = (
            args.output or f"mnemosyne_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        results = evaluator.run_full_evaluation(output_path)

    print("\n✅ Evaluation completed!")


if __name__ == "__main__":
    main()
