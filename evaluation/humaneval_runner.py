#!/usr/bin/env python3
"""
HumanEval Evaluation Runner for ByteDance PMA Models
Evaluates code generation capabilities of trained diffusion models
"""
import ast
import json
import logging
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import mlflow
import torch
from datasets import load_dataset
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class HumanEvalRunner:
    def __init__(self, model_path: str = None, model_name: str = "gpt2"):
        """Initialize HumanEval evaluation runner"""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Load tokenizer
        logger.info("Loading tokenizer...")
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model
        logger.info(f"Loading model: {model_name}")
        if model_path and os.path.exists(model_path):
            logger.info(f"Loading trained model from: {model_path}")
            self.model = GPT2LMHeadModel.from_pretrained(model_path)
        else:
            logger.info(f"Loading base model: {model_name}")
            self.model = GPT2LMHeadModel.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

        # Model info
        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Model loaded: {total_params/1e6:.1f}M parameters")

    def load_humaneval(self) -> List[Dict[str, Any]]:
        """Load HumanEval dataset"""
        logger.info("Loading HumanEval dataset...")
        try:
            # Try to load from HuggingFace
            dataset = load_dataset("openai_humaneval", split="test")
            problems = []
            for item in dataset:
                problems.append(
                    {
                        "task_id": item["task_id"],
                        "prompt": item["prompt"],
                        "canonical_solution": item["canonical_solution"],
                        "test": item["test"],
                        "entry_point": item["entry_point"],
                    }
                )
            logger.info(f"Loaded {len(problems)} HumanEval problems")
            return problems
        except Exception as e:
            logger.error(f"Failed to load HumanEval: {e}")
            # Fallback to manual examples
            return self._get_sample_problems()

    def _get_sample_problems(self) -> List[Dict[str, Any]]:
        """Get sample HumanEval-style problems if dataset unavailable"""
        return [
            {
                "task_id": "HumanEval/0",
                "prompt": 'from typing import List\n\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    """ Check if in given list of numbers, are any two numbers closer to each other than\n    given threshold.\n    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)\n    False\n    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)\n    True\n    """\n',
                "canonical_solution": "    for idx, elem in enumerate(numbers):\n        for idx2, elem2 in enumerate(numbers):\n            if idx != idx2:\n                distance = abs(elem - elem2)\n                if distance < threshold:\n                    return True\n\n    return False\n",
                "test": "def check(candidate):\n    assert candidate([1.0, 2.0, 3.0], 0.5) == False\n    assert candidate([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3) == True\n",
                "entry_point": "has_close_elements",
            },
            {
                "task_id": "HumanEval/1",
                "prompt": "from typing import List\n\n\ndef separate_paren_groups(paren_string: str) -> List[str]:\n    \"\"\" Input to this function is a string containing multiple groups of nested parentheses. Your goal is to\n    separate those group and return the list of those. Separate groups are balanced (each open brace is properly closed)\n    and not nested within each other\n    Example:\n    >>> separate_paren_groups('( ) (( )) (( )( ))')\n    ['()', '(())', '(()())']    \n    \"\"\"\n",
                "canonical_solution": "    result = []\n    current_string = []\n    current_depth = 0\n\n    for c in paren_string:\n        if c == '(':\n            current_depth += 1\n            current_string.append(c)\n        elif c == ')':\n            current_depth -= 1\n            current_string.append(c)\n\n            if current_depth == 0:\n                result.append(''.join(current_string))\n                current_string.clear()\n\n    return result\n",
                "test": "def check(candidate):\n    assert candidate('( ) (( )) (( )( ))') == ['()', '(())', '(()())']\n",
                "entry_point": "separate_paren_groups",
            },
        ]

    def generate_completion(
        self,
        prompt: str,
        max_length: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        num_samples: int = 1,
    ) -> List[str]:
        """Generate code completion for given prompt"""
        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)

        completions = []
        with torch.no_grad():
            for _ in range(num_samples):
                outputs = self.model.generate(
                    inputs,
                    max_length=min(len(inputs[0]) + max_length, 1024),
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                )

                completion = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                # Extract only the generated part
                completion = completion[len(prompt) :]
                completions.append(completion)

        return completions

    def extract_function_body(self, completion: str, entry_point: str) -> str:
        """Extract function body from completion"""
        try:
            # Find the function definition
            lines = completion.split("\n")
            function_lines = []
            in_function = False
            indent_level = None

            for line in lines:
                # Skip empty lines at the beginning
                if not line.strip() and not in_function:
                    continue

                # Check if we're starting the function body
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
                    # If we hit a non-indented line (except empty), we're done
                    if (
                        line.strip()
                        and not line.startswith(" " * indent_level)
                        and not line.startswith("\t")
                    ):
                        break
                    function_lines.append(line)

            return "\n".join(function_lines)
        except Exception as e:
            logger.warning(f"Failed to extract function body: {e}")
            return completion

    def execute_test(self, solution: str, test_code: str, entry_point: str) -> Dict[str, Any]:
        """Execute test case for generated solution"""
        try:
            # Create complete function code
            complete_code = f"{solution}\n\n{test_code}\ncheck({entry_point})"

            # Create temporary file
            with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
                f.write(complete_code)
                temp_file = f.name

            try:
                # Execute the code
                result = subprocess.run(
                    [sys.executable, temp_file], capture_output=True, text=True, timeout=10
                )

                success = result.returncode == 0
                output = result.stdout if success else result.stderr

                return {"passed": success, "output": output, "error": None if success else output}

            finally:
                os.unlink(temp_file)

        except subprocess.TimeoutExpired:
            return {"passed": False, "output": "", "error": "Timeout: execution took too long"}
        except Exception as e:
            return {"passed": False, "output": "", "error": f"Execution error: {str(e)}"}

    def evaluate_problem(
        self, problem: Dict[str, Any], num_samples: int = 10, temperature: float = 0.7
    ) -> Dict[str, Any]:
        """Evaluate a single HumanEval problem"""
        task_id = problem["task_id"]
        prompt = problem["prompt"]
        test_code = problem["test"]
        entry_point = problem["entry_point"]

        logger.info(f"Evaluating {task_id}...")

        # Generate completions
        completions = self.generate_completion(
            prompt, max_length=256, temperature=temperature, num_samples=num_samples
        )

        results = []
        passed_count = 0

        for i, completion in enumerate(completions):
            # Extract function body
            solution_body = self.extract_function_body(completion, entry_point)
            complete_solution = prompt + solution_body

            # Execute test
            test_result = self.execute_test(complete_solution, test_code, entry_point)

            if test_result["passed"]:
                passed_count += 1

            results.append(
                {
                    "sample_id": i,
                    "completion": completion,
                    "solution": complete_solution,
                    "passed": test_result["passed"],
                    "output": test_result["output"],
                    "error": test_result["error"],
                }
            )

        pass_at_k = passed_count / num_samples if num_samples > 0 else 0

        return {
            "task_id": task_id,
            "prompt": prompt,
            "num_samples": num_samples,
            "passed_samples": passed_count,
            "pass_at_k": pass_at_k,
            "results": results,
        }

    def run_evaluation(
        self, num_samples: int = 10, temperature: float = 0.7, max_problems: int = None
    ) -> Dict[str, Any]:
        """Run full HumanEval evaluation"""
        logger.info(f"Starting HumanEval evaluation with {num_samples} samples per problem")

        # Load problems
        problems = self.load_humaneval()
        if max_problems:
            problems = problems[:max_problems]
            logger.info(f"Limiting evaluation to {max_problems} problems")

        evaluation_results = []
        total_passed = 0
        total_samples = 0

        for problem in problems:
            result = self.evaluate_problem(problem, num_samples, temperature)
            evaluation_results.append(result)

            total_passed += result["passed_samples"]
            total_samples += result["num_samples"]

            logger.info(
                f"{result['task_id']}: {result['passed_samples']}/{result['num_samples']} passed (pass@{num_samples}: {result['pass_at_k']:.3f})"
            )

        # Calculate overall metrics
        overall_pass_rate = total_passed / total_samples if total_samples > 0 else 0

        final_results = {
            "model_info": {
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "device": str(self.device),
            },
            "evaluation_config": {
                "num_samples": num_samples,
                "temperature": temperature,
                "num_problems": len(problems),
            },
            "metrics": {
                "pass_at_k": overall_pass_rate,
                "total_passed": total_passed,
                "total_samples": total_samples,
                "problems_evaluated": len(problems),
            },
            "detailed_results": evaluation_results,
            "timestamp": datetime.now().isoformat(),
        }

        logger.info("=" * 60)
        logger.info("HumanEval Evaluation Results")
        logger.info("=" * 60)
        logger.info(f"Problems evaluated: {len(problems)}")
        logger.info(f"Samples per problem: {num_samples}")
        logger.info(
            f"Overall pass@{num_samples}: {overall_pass_rate:.3f} ({total_passed}/{total_samples})"
        )
        logger.info("=" * 60)

        return final_results

    def save_results(self, results: Dict[str, Any], output_file: str = None):
        """Save evaluation results to file"""
        if not output_file:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"humaneval_results_{timestamp}.json"

        logger.info(f"Saving results to {output_file}")
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)

        return output_file

    def log_to_mlflow(self, results: Dict[str, Any], experiment_name: str = "humaneval_evaluation"):
        """Log results to MLflow"""
        try:
            mlflow.set_experiment(experiment_name)

            with mlflow.start_run(run_name=f"humaneval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
                # Log metrics
                mlflow.log_metric("pass_at_k", results["metrics"]["pass_at_k"])
                mlflow.log_metric("total_passed", results["metrics"]["total_passed"])
                mlflow.log_metric("total_samples", results["metrics"]["total_samples"])
                mlflow.log_metric("problems_evaluated", results["metrics"]["problems_evaluated"])

                # Log parameters
                mlflow.log_param("num_samples", results["evaluation_config"]["num_samples"])
                mlflow.log_param("temperature", results["evaluation_config"]["temperature"])
                mlflow.log_param("model_parameters", results["model_info"]["parameters"])
                mlflow.log_param("device", results["model_info"]["device"])

                # Log detailed results as artifact
                results_file = self.save_results(results)
                mlflow.log_artifact(results_file)

                logger.info("Results logged to MLflow successfully")

        except Exception as e:
            logger.warning(f"Failed to log to MLflow: {e}")


def main():
    """Main evaluation function"""
    import argparse

    parser = argparse.ArgumentParser(description="Run HumanEval evaluation on trained models")
    parser.add_argument("--model_path", type=str, help="Path to trained model")
    parser.add_argument("--model_name", type=str, default="gpt2", help="Base model name")
    parser.add_argument("--num_samples", type=int, default=10, help="Number of samples per problem")
    parser.add_argument("--temperature", type=float, default=0.7, help="Generation temperature")
    parser.add_argument("--max_problems", type=int, help="Maximum number of problems to evaluate")
    parser.add_argument("--output_file", type=str, help="Output file for results")
    parser.add_argument("--mlflow_uri", type=str, help="MLflow tracking URI")
    parser.add_argument(
        "--experiment_name", type=str, default="humaneval_evaluation", help="MLflow experiment name"
    )

    args = parser.parse_args()

    # Setup MLflow if provided
    if args.mlflow_uri:
        mlflow.set_tracking_uri(args.mlflow_uri)
        logger.info(f"MLflow tracking URI set to: {args.mlflow_uri}")

    # Initialize evaluator
    evaluator = HumanEvalRunner(model_path=args.model_path, model_name=args.model_name)

    # Run evaluation
    results = evaluator.run_evaluation(
        num_samples=args.num_samples, temperature=args.temperature, max_problems=args.max_problems
    )

    # Save results
    results_file = evaluator.save_results(results, args.output_file)

    # Log to MLflow
    if args.mlflow_uri:
        evaluator.log_to_mlflow(results, args.experiment_name)

    logger.info(f"Evaluation completed! Results saved to: {results_file}")
    logger.info(f"Final pass@{args.num_samples}: {results['metrics']['pass_at_k']:.3f}")


if __name__ == "__main__":
    main()
