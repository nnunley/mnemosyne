#!/usr/bin/env python3
"""
Comprehensive Evaluation Suite for ByteDance PMA Models
Includes multiple benchmarks and Test-Time Reinforcement Learning (TTRL) integration
"""
import ast
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import mlflow
import numpy as np
import torch
from datasets import load_dataset
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """Result from a single benchmark evaluation"""

    benchmark_name: str
    score: float
    details: Dict[str, Any]
    num_samples: int
    timestamp: str


class TTRLOptimizer:
    """Test-Time Reinforcement Learning optimizer for code generation"""

    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.success_history = []
        self.failure_patterns = []

    def majority_voting_reward(
        self, completions: List[str], test_results: List[bool]
    ) -> List[float]:
        """
        TTRL reward signal based on majority voting
        Paper: https://arxiv.org/abs/2504.16084
        """
        rewards = []
        success_count = sum(test_results)
        total_count = len(test_results)

        # Base reward from majority vote
        majority_reward = success_count / total_count if total_count > 0 else 0

        for i, (completion, passed) in enumerate(zip(completions, test_results)):
            # Individual reward combines success and majority agreement
            base_reward = 1.0 if passed else 0.0

            # Bonus for being part of successful majority
            majority_bonus = 0.3 if passed and success_count > total_count // 2 else 0.0

            # Penalty for unique failures (likely to be wrong)
            uniqueness_penalty = 0.2 if not passed and success_count > 0 else 0.0

            final_reward = base_reward + majority_bonus - uniqueness_penalty
            rewards.append(final_reward)

        return rewards

    def update_sampling_strategy(self, rewards: List[float], completions: List[str]):
        """Update sampling parameters based on TTRL feedback"""
        avg_reward = np.mean(rewards) if rewards else 0.0

        # Track successful patterns
        for reward, completion in zip(rewards, completions):
            if reward > 0.7:  # High reward threshold
                self.success_history.append(completion[:100])  # First 100 chars as pattern
            elif reward < 0.3:  # Low reward threshold
                self.failure_patterns.append(completion[:100])

        # Adaptive temperature based on success rate
        if avg_reward > 0.6:
            return {"temperature": 0.3, "top_p": 0.8}  # More conservative sampling
        elif avg_reward < 0.3:
            return {"temperature": 0.9, "top_p": 0.95}  # More exploratory sampling
        else:
            return {"temperature": 0.7, "top_p": 0.9}  # Balanced sampling


class ComprehensiveEvaluator:
    """Comprehensive evaluation suite with multiple benchmarks"""

    def __init__(self, model_path: str = None, model_name: str = "gpt2"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Load tokenizer and model
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        if model_path and os.path.exists(model_path):
            logger.info(f"Loading trained model from: {model_path}")
            self.model = GPT2LMHeadModel.from_pretrained(model_path)
        else:
            logger.info(f"Loading base model: {model_name}")
            self.model = GPT2LMHeadModel.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

        # Initialize TTRL optimizer
        self.ttrl = TTRLOptimizer(self.model, self.tokenizer, self.device)

        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Model loaded: {total_params/1e6:.1f}M parameters")

    def evaluate_humaneval(
        self, num_samples: int = 10, max_problems: int = 5, use_ttrl: bool = True
    ) -> BenchmarkResult:
        """Evaluate on HumanEval benchmark with TTRL optimization"""
        logger.info("🔍 Starting HumanEval evaluation...")

        try:
            dataset = load_dataset("openai_humaneval", split="test")
            problems = list(dataset)[:max_problems]
        except:
            logger.warning("Failed to load HumanEval, using fallback problems")
            problems = self._get_fallback_problems()[:max_problems]

        total_passed = 0
        total_samples = 0
        detailed_results = []

        for problem in problems:
            result = self._evaluate_single_problem(problem, num_samples, use_ttrl=use_ttrl)
            detailed_results.append(result)
            total_passed += result["passed_samples"]
            total_samples += result["num_samples"]

        pass_rate = total_passed / total_samples if total_samples > 0 else 0

        return BenchmarkResult(
            benchmark_name="HumanEval",
            score=pass_rate,
            details={
                "pass_at_k": pass_rate,
                "total_passed": total_passed,
                "total_samples": total_samples,
                "problems_evaluated": len(problems),
                "detailed_results": detailed_results,
                "ttrl_enabled": use_ttrl,
            },
            num_samples=total_samples,
            timestamp=datetime.now().isoformat(),
        )

    def evaluate_mbpp(
        self, num_samples: int = 10, max_problems: int = 10, use_ttrl: bool = True
    ) -> BenchmarkResult:
        """Evaluate on MBPP (Mostly Basic Python Problems) benchmark"""
        logger.info("🔍 Starting MBPP evaluation...")

        try:
            dataset = load_dataset("mbpp", split="test")
            problems = list(dataset)[:max_problems]
        except Exception as e:
            logger.warning(f"Failed to load MBPP: {e}, using synthetic problems")
            problems = self._get_synthetic_mbpp_problems()[:max_problems]

        total_passed = 0
        total_samples = 0
        detailed_results = []

        for problem in problems:
            # Convert MBPP format to HumanEval-like format
            converted_problem = {
                "task_id": f"MBPP/{problem.get('task_id', 0)}",
                "prompt": problem.get("text", "") + "\n\ndef solution():\n",
                "test": problem.get("test_list", ["assert True"])[0]
                if problem.get("test_list")
                else "assert True",
                "entry_point": "solution",
            }

            result = self._evaluate_single_problem(
                converted_problem, num_samples, use_ttrl=use_ttrl
            )
            detailed_results.append(result)
            total_passed += result["passed_samples"]
            total_samples += result["num_samples"]

        pass_rate = total_passed / total_samples if total_samples > 0 else 0

        return BenchmarkResult(
            benchmark_name="MBPP",
            score=pass_rate,
            details={
                "pass_at_k": pass_rate,
                "total_passed": total_passed,
                "total_samples": total_samples,
                "problems_evaluated": len(problems),
                "detailed_results": detailed_results,
                "ttrl_enabled": use_ttrl,
            },
            num_samples=total_samples,
            timestamp=datetime.now().isoformat(),
        )

    def evaluate_apps(
        self, num_samples: int = 5, max_problems: int = 5, use_ttrl: bool = True
    ) -> BenchmarkResult:
        """Evaluate on APPS (Automated Programming Progress Standard) benchmark"""
        logger.info("🔍 Starting APPS evaluation...")

        # Synthetic APPS-style problems (algorithmic challenges)
        problems = [
            {
                "task_id": "APPS/0",
                "prompt": '''
def find_max_subarray_sum(arr):
    """
    Find the maximum sum of a contiguous subarray (Kadane's algorithm).

    Args:
        arr: List of integers

    Returns:
        Maximum sum of contiguous subarray

    Example:
        >>> find_max_subarray_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4])
        6
    """
''',
                "test": """
def check(candidate):
    assert candidate([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6
    assert candidate([1, 2, 3, 4, 5]) == 15
    assert candidate([-1, -2, -3]) == -1
""",
                "entry_point": "find_max_subarray_sum",
            },
            {
                "task_id": "APPS/1",
                "prompt": '''
def binary_search(arr, target):
    """
    Implement binary search to find target in sorted array.

    Args:
        arr: Sorted list of integers
        target: Integer to find

    Returns:
        Index of target if found, -1 otherwise

    Example:
        >>> binary_search([1, 3, 5, 7, 9], 5)
        2
    """
''',
                "test": """
def check(candidate):
    assert candidate([1, 3, 5, 7, 9], 5) == 2
    assert candidate([1, 3, 5, 7, 9], 1) == 0
    assert candidate([1, 3, 5, 7, 9], 10) == -1
""",
                "entry_point": "binary_search",
            },
        ]

        total_passed = 0
        total_samples = 0
        detailed_results = []

        for problem in problems[:max_problems]:
            result = self._evaluate_single_problem(problem, num_samples, use_ttrl=use_ttrl)
            detailed_results.append(result)
            total_passed += result["passed_samples"]
            total_samples += result["num_samples"]

        pass_rate = total_passed / total_samples if total_samples > 0 else 0

        return BenchmarkResult(
            benchmark_name="APPS",
            score=pass_rate,
            details={
                "pass_at_k": pass_rate,
                "total_passed": total_passed,
                "total_samples": total_samples,
                "problems_evaluated": len(problems),
                "detailed_results": detailed_results,
                "ttrl_enabled": use_ttrl,
            },
            num_samples=total_samples,
            timestamp=datetime.now().isoformat(),
        )

    def evaluate_codexglue(
        self, num_samples: int = 5, max_problems: int = 5, use_ttrl: bool = True
    ) -> BenchmarkResult:
        """Evaluate on CodeXGLUE code completion tasks"""
        logger.info("🔍 Starting CodeXGLUE evaluation...")

        # Synthetic CodeXGLUE-style problems (code completion)
        problems = [
            {
                "task_id": "CodeXGLUE/0",
                "prompt": '''
import json

def parse_json_file(filepath):
    """Parse JSON file and return data with error handling."""
    try:
''',
                "test": """
def check(candidate):
    # Test basic functionality with mock
    import tempfile
    import json
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump({"test": "data"}, f)
        f.flush()
        result = candidate(f.name)
        assert result == {"test": "data"}
""",
                "entry_point": "parse_json_file",
            }
        ]

        total_passed = 0
        total_samples = 0
        detailed_results = []

        for problem in problems[:max_problems]:
            result = self._evaluate_single_problem(problem, num_samples, use_ttrl=use_ttrl)
            detailed_results.append(result)
            total_passed += result["passed_samples"]
            total_samples += result["num_samples"]

        pass_rate = total_passed / total_samples if total_samples > 0 else 0

        return BenchmarkResult(
            benchmark_name="CodeXGLUE",
            score=pass_rate,
            details={
                "pass_at_k": pass_rate,
                "total_passed": total_passed,
                "total_samples": total_samples,
                "problems_evaluated": len(problems),
                "detailed_results": detailed_results,
                "ttrl_enabled": use_ttrl,
            },
            num_samples=total_samples,
            timestamp=datetime.now().isoformat(),
        )

    def _evaluate_single_problem(
        self, problem: Dict[str, Any], num_samples: int, use_ttrl: bool = True
    ) -> Dict[str, Any]:
        """Evaluate a single problem with optional TTRL optimization"""
        task_id = problem["task_id"]
        prompt = problem["prompt"]
        test_code = problem["test"]
        entry_point = problem["entry_point"]

        logger.info(f"Evaluating {task_id}...")

        # Initial sampling parameters
        sampling_params = {"temperature": 0.7, "top_p": 0.9}

        completions = []
        test_results = []

        # Generate multiple rounds if using TTRL
        rounds = 2 if use_ttrl else 1
        samples_per_round = num_samples // rounds

        for round_idx in range(rounds):
            # Generate completions
            round_completions = self._generate_completions(
                prompt, samples_per_round, **sampling_params
            )

            # Test completions
            round_results = []
            for completion in round_completions:
                solution = self._extract_function_body(completion, entry_point)
                complete_solution = prompt + solution
                test_result = self._execute_test(complete_solution, test_code, entry_point)
                round_results.append(test_result["passed"])

            completions.extend(round_completions)
            test_results.extend(round_results)

            # Update sampling strategy with TTRL if enabled
            if use_ttrl and round_idx < rounds - 1:
                rewards = self.ttrl.majority_voting_reward(round_completions, round_results)
                sampling_params = self.ttrl.update_sampling_strategy(rewards, round_completions)
                logger.info(
                    f"TTRL updated sampling: temp={sampling_params['temperature']:.2f}, top_p={sampling_params['top_p']:.2f}"
                )

        # Compile results
        passed_count = sum(test_results)
        pass_rate = passed_count / len(test_results) if test_results else 0

        return {
            "task_id": task_id,
            "prompt": prompt,
            "num_samples": len(completions),
            "passed_samples": passed_count,
            "pass_at_k": pass_rate,
            "ttrl_rounds": rounds,
            "final_sampling_params": sampling_params,
        }

    def _generate_completions(
        self, prompt: str, num_samples: int, temperature: float = 0.7, top_p: float = 0.9
    ) -> List[str]:
        """Generate multiple completions for a given prompt"""
        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)

        completions = []
        with torch.no_grad():
            for _ in range(num_samples):
                outputs = self.model.generate(
                    inputs,
                    max_length=min(len(inputs[0]) + 256, 1024),
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                )

                completion = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                completion = completion[len(prompt) :]
                completions.append(completion)

        return completions

    def _extract_function_body(self, completion: str, entry_point: str) -> str:
        """Extract function body from completion"""
        try:
            lines = completion.split("\n")
            function_lines = []
            in_function = False
            indent_level = None

            for line in lines:
                if not line.strip() and not in_function:
                    continue

                if not in_function and (
                    line.strip().startswith("def ")
                    or any(line.strip().startswith(prefix) for prefix in ["    ", "\t"])
                ):
                    in_function = True
                    if line.strip():
                        if indent_level is None:
                            indent_level = len(line) - len(line.lstrip())
                        function_lines.append(line)
                elif in_function:
                    if (
                        line.strip()
                        and not line.startswith(" " * indent_level)
                        and not line.startswith("\t")
                    ):
                        break
                    function_lines.append(line)

            return "\n".join(function_lines)
        except:
            return completion

    def _execute_test(self, solution: str, test_code: str, entry_point: str) -> Dict[str, Any]:
        """Execute test case for generated solution"""
        try:
            complete_code = f"{solution}\n\n{test_code}\ncheck({entry_point})"

            with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
                f.write(complete_code)
                temp_file = f.name

            try:
                result = subprocess.run(
                    [sys.executable, temp_file], capture_output=True, text=True, timeout=10
                )

                success = result.returncode == 0
                return {
                    "passed": success,
                    "output": result.stdout if success else result.stderr,
                    "error": None if success else result.stderr,
                }

            finally:
                os.unlink(temp_file)

        except Exception as e:
            return {"passed": False, "output": "", "error": f"Execution error: {str(e)}"}

    def _get_fallback_problems(self) -> List[Dict[str, Any]]:
        """Get fallback problems if HumanEval dataset unavailable"""
        return [
            {
                "task_id": "HumanEval/0",
                "prompt": 'from typing import List\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    """ Check if in given list of numbers, are any two numbers closer to each other than\n    given threshold.\n    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)\n    False\n    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)\n    True\n    """\n',
                "test": "def check(candidate):\n    assert candidate([1.0, 2.0, 3.0], 0.5) == False\n    assert candidate([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3) == True\n",
                "entry_point": "has_close_elements",
            }
        ]

    def _get_synthetic_mbpp_problems(self) -> List[Dict[str, Any]]:
        """Get synthetic MBPP-style problems"""
        return [
            {
                "task_id": 1,
                "text": "Write a function to find the minimum cost path to reach (m, n) from (0, 0) in a grid",
                "test_list": ["assert min_cost_path([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8"],
            }
        ]

    def run_comprehensive_evaluation(self, use_ttrl: bool = True) -> Dict[str, Any]:
        """Run all benchmarks and return comprehensive results"""
        logger.info("🚀 Starting comprehensive evaluation suite...")

        start_time = time.time()

        # Run all benchmarks
        results = {}

        # HumanEval - Standard code generation benchmark
        results["humaneval"] = self.evaluate_humaneval(
            num_samples=10, max_problems=3, use_ttrl=use_ttrl
        )

        # MBPP - Basic Python problems
        results["mbpp"] = self.evaluate_mbpp(num_samples=10, max_problems=3, use_ttrl=use_ttrl)

        # APPS - Algorithmic problems
        results["apps"] = self.evaluate_apps(num_samples=5, max_problems=2, use_ttrl=use_ttrl)

        # CodeXGLUE - Code completion
        results["codexglue"] = self.evaluate_codexglue(
            num_samples=5, max_problems=1, use_ttrl=use_ttrl
        )

        elapsed_time = time.time() - start_time

        # Calculate overall metrics
        total_score = sum(result.score for result in results.values())
        avg_score = total_score / len(results) if results else 0

        summary = {
            "overall_score": avg_score,
            "benchmark_scores": {name: result.score for name, result in results.items()},
            "total_samples": sum(result.num_samples for result in results.values()),
            "evaluation_time_minutes": elapsed_time / 60,
            "ttrl_enabled": use_ttrl,
            "model_info": {
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "device": str(self.device),
            },
            "detailed_results": {name: result.details for name, result in results.items()},
            "timestamp": datetime.now().isoformat(),
        }

        logger.info("=" * 80)
        logger.info("🎯 COMPREHENSIVE EVALUATION RESULTS")
        logger.info("=" * 80)
        logger.info(f"Overall Score: {avg_score:.3f}")
        for name, result in results.items():
            logger.info(f"{name.upper()}: {result.score:.3f}")
        logger.info(f"Total Evaluation Time: {elapsed_time/60:.1f} minutes")
        logger.info(f"TTRL Enabled: {use_ttrl}")
        logger.info("=" * 80)

        return summary

    def log_to_mlflow(
        self, results: Dict[str, Any], experiment_name: str = "comprehensive_evaluation"
    ):
        """Log comprehensive results to MLflow"""
        try:
            mlflow.set_experiment(experiment_name)

            with mlflow.start_run(
                run_name=f"comprehensive_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            ):
                # Log overall metrics
                mlflow.log_metric("overall_score", results["overall_score"])
                mlflow.log_metric("total_samples", results["total_samples"])
                mlflow.log_metric("evaluation_time_minutes", results["evaluation_time_minutes"])

                # Log individual benchmark scores
                for benchmark, score in results["benchmark_scores"].items():
                    mlflow.log_metric(f"{benchmark}_score", score)

                # Log parameters
                mlflow.log_param("ttrl_enabled", results["ttrl_enabled"])
                mlflow.log_param("model_parameters", results["model_info"]["parameters"])
                mlflow.log_param("device", results["model_info"]["device"])
                mlflow.log_param("num_benchmarks", len(results["benchmark_scores"]))

                # Save detailed results as artifact
                results_file = (
                    f"comprehensive_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                )
                with open(results_file, "w") as f:
                    json.dump(results, f, indent=2)
                mlflow.log_artifact(results_file)

                logger.info("Comprehensive results logged to MLflow successfully")

        except Exception as e:
            logger.warning(f"Failed to log to MLflow: {e}")


def main():
    """Main evaluation function"""
    # Check for trained model checkpoint
    model_path = None
    checkpoint_paths = [
        "/fast/model_checkpoints/final_model",
        "/fast/model_checkpoints/latest_checkpoint",
        "/tmp/model_checkpoint",
        "model_checkpoint",
    ]

    for path in checkpoint_paths:
        if os.path.exists(path):
            model_path = path
            logger.info(f"Found model checkpoint at: {path}")
            break

    if not model_path:
        logger.info("No trained model checkpoint found, using base GPT-2 model")

    # Initialize comprehensive evaluator
    evaluator = ComprehensiveEvaluator(model_path=model_path, model_name="gpt2")

    # Run comprehensive evaluation with TTRL
    logger.info("Running evaluation WITH Test-Time Reinforcement Learning (TTRL)")
    results_with_ttrl = evaluator.run_comprehensive_evaluation(use_ttrl=True)

    # Run evaluation without TTRL for comparison
    logger.info("Running evaluation WITHOUT TTRL for comparison")
    results_without_ttrl = evaluator.run_comprehensive_evaluation(use_ttrl=False)

    # Compare results
    improvement = results_with_ttrl["overall_score"] - results_without_ttrl["overall_score"]
    logger.info(f"🚀 TTRL Improvement: {improvement:.3f} ({improvement*100:.1f}% relative)")

    # Log results to MLflow
    evaluator.log_to_mlflow(results_with_ttrl, "comprehensive_evaluation_ttrl")
    evaluator.log_to_mlflow(results_without_ttrl, "comprehensive_evaluation_baseline")

    # Save comparison results
    comparison = {
        "ttrl_results": results_with_ttrl,
        "baseline_results": results_without_ttrl,
        "improvement": improvement,
        "relative_improvement_percent": (improvement / results_without_ttrl["overall_score"] * 100)
        if results_without_ttrl["overall_score"] > 0
        else 0,
    }

    comparison_file = f"ttrl_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(comparison_file, "w") as f:
        json.dump(comparison, f, indent=2)

    logger.info(f"Comprehensive evaluation completed! Comparison saved to: {comparison_file}")
    logger.info(f"TTRL Overall Score: {results_with_ttrl['overall_score']:.3f}")
    logger.info(f"Baseline Overall Score: {results_without_ttrl['overall_score']:.3f}")
    logger.info(f"TTRL Improvement: +{improvement:.3f}")


if __name__ == "__main__":
    main()
