#!/usr/bin/env python3
"""
HumanEval Benchmark Validator

Evaluates models on the HumanEval dataset:
- 164 hand-written programming problems
- Tests functional correctness of code generation
- Pass@k metrics (typically pass@1, pass@10, pass@100)

Reference: https://github.com/openai/human-eval
"""

import ast
import json
import logging
import multiprocessing
import os
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class HumanEvalProblem:
    """Single HumanEval problem."""
    task_id: str
    prompt: str
    entry_point: str
    canonical_solution: str
    test: str
    
    def get_prompt_with_instruction(self) -> str:
        """Get prompt with instruction for completion."""
        return f"{self.prompt}\n    # Complete the function\n"


@dataclass
class HumanEvalResult:
    """Result of evaluating a single HumanEval problem."""
    task_id: str
    passed: bool
    completion: str
    execution_time: float
    error_message: Optional[str] = None
    test_results: Optional[Dict[str, bool]] = None


class HumanEvalValidator:
    """
    Validator for HumanEval benchmark.
    
    Evaluates model's ability to generate functionally correct Python code.
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        device: torch.device,
        num_samples_per_task: int = 1,
        temperature: float = 0.8,
        max_length: int = 512,
        timeout: int = 5,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.num_samples_per_task = num_samples_per_task
        self.temperature = temperature
        self.max_length = max_length
        self.timeout = timeout
        
        # Load HumanEval problems
        self.problems = self._load_humaneval_problems()
        
        # Metrics storage
        self.results = []
        
    def _load_humaneval_problems(self) -> List[HumanEvalProblem]:
        """Load HumanEval problems."""
        # In production, load from the official dataset
        # For now, include a few example problems
        problems = [
            HumanEvalProblem(
                task_id="HumanEval/0",
                prompt='from typing import List\n\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    """ Check if in given list of numbers, are any two numbers closer to each other than\n    given threshold.\n    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)\n    False\n    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)\n    True\n    """',
                entry_point="has_close_elements",
                canonical_solution="    for idx, elem in enumerate(numbers):\n        for idx2, elem2 in enumerate(numbers):\n            if idx != idx2:\n                distance = abs(elem - elem2)\n                if distance < threshold:\n                    return True\n\n    return False\n",
                test="def check(candidate):\n    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) == True\n    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) == False\n    assert candidate([1.0, 2.0, 5.9, 4.0, 5.0], 0.95) == True\n    assert candidate([1.0, 2.0, 5.9, 4.0, 5.0], 0.8) == False\n    assert candidate([1.0, 2.0, 3.0, 4.0, 5.0, 2.0], 0.1) == True\n"
            ),
            HumanEvalProblem(
                task_id="HumanEval/1",
                prompt='from typing import List\n\n\ndef separate_paren_groups(paren_string: str) -> List[str]:\n    """ Input to this function is a string containing multiple groups of nested parentheses. Your goal is to\n    separate those group into separate strings and return the list of those.\n    Separate groups are balanced (each open brace is properly closed) and not nested within each other\n    Ignore any spaces in the input string.\n    >>> separate_paren_groups(\'( ) (( )) (( )( ))\')\n    [\'()\', \'(())\', \'(()())\']\n    """',
                entry_point="separate_paren_groups",
                canonical_solution="    result = []\n    current_string = []\n    current_depth = 0\n\n    for c in paren_string:\n        if c == '(':\n            current_depth += 1\n            current_string.append(c)\n        elif c == ')':\n            current_depth -= 1\n            current_string.append(c)\n\n            if current_depth == 0:\n                result.append(''.join(current_string))\n                current_string.clear()\n\n    return result\n",
                test="def check(candidate):\n    assert candidate('(()()) ((())) () ((())()())') == ['(()())', '((()))', '()', '((())()())']\n    assert candidate('() (()) ((())) (((())))') == ['()', '(())', '((()))', '(((())))']\n    assert candidate('(()(())((())))') == ['(()(())((())))']\n"
            ),
            HumanEvalProblem(
                task_id="HumanEval/2",
                prompt='def truncate_number(number: float) -> float:\n    """ Given a positive floating point number, it can be decomposed into\n    and integer part (largest integer smaller than given number) and decimals\n    (leftover part always smaller than 1).\n\n    Return the decimal part of the number.\n    >>> truncate_number(3.5)\n    0.5\n    """',
                entry_point="truncate_number",
                canonical_solution="    return number % 1.0\n",
                test="def check(candidate):\n    assert candidate(3.5) == 0.5\n    assert candidate(1.33) == 0.33\n    assert candidate(123.456) == 0.456\n"
            ),
        ]
        
        logger.info(f"Loaded {len(problems)} HumanEval problems")
        return problems
    
    def generate_completion(self, problem: HumanEvalProblem) -> Tuple[str, float]:
        """Generate code completion for a problem."""
        start_time = time.time()
        
        # Prepare prompt
        prompt = problem.prompt
        
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
        ).to(self.device)
        
        # Generate
        self.model.eval()
        with torch.no_grad():
            if hasattr(self.model, 'generate_optimized'):
                outputs, _ = self.model.generate_optimized(
                    input_ids=inputs['input_ids'],
                    max_new_tokens=self.max_length,
                    temperature=self.temperature,
                    do_sample=True,
                    top_p=0.95,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            else:
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_length,
                    temperature=self.temperature,
                    do_sample=True,
                    top_p=0.95,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
        
        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract the completion (everything after the prompt)
        completion = generated_text[len(prompt):]
        
        # Clean up the completion
        completion = self._clean_completion(completion, problem.entry_point)
        
        generation_time = time.time() - start_time
        return completion, generation_time
    
    def _clean_completion(self, completion: str, entry_point: str) -> str:
        """Clean and extract the function implementation."""
        # Remove any text after the function ends
        lines = completion.split('\n')
        cleaned_lines = []
        indent_level = None
        in_function = False
        
        for line in lines:
            # Skip empty lines at the beginning
            if not cleaned_lines and not line.strip():
                continue
                
            # Check if we're starting the function body
            if not in_function and line.strip() and not line.startswith((' ', '\t')):
                # We've hit a non-indented line that's not part of the function
                break
                
            if line.strip() or in_function:
                # Detect the indentation level
                if indent_level is None and line.strip():
                    indent_level = len(line) - len(line.lstrip())
                    in_function = True
                
                # Check if we're still in the function
                if in_function and line.strip():
                    current_indent = len(line) - len(line.lstrip())
                    if current_indent < indent_level:
                        # We've exited the function
                        break
                
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def execute_completion(self, problem: HumanEvalProblem, completion: str) -> Tuple[bool, Optional[str]]:
        """Execute the completion against test cases."""
        # Combine prompt and completion
        full_code = problem.prompt + completion
        
        # Add test execution
        test_code = f"""
{full_code}

{problem.test}

# Run the test
check({problem.entry_point})
"""
        
        # Execute in a subprocess with timeout
        try:
            result = subprocess.run(
                ["python", "-c", test_code],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            
            if result.returncode == 0:
                return True, None
            else:
                return False, result.stderr
                
        except subprocess.TimeoutExpired:
            return False, "Execution timeout"
        except Exception as e:
            return False, str(e)
    
    def evaluate_problem(self, problem: HumanEvalProblem) -> HumanEvalResult:
        """Evaluate a single problem."""
        # Generate completion
        completion, exec_time = self.generate_completion(problem)
        
        # Execute and test
        passed, error = self.execute_completion(problem, completion)
        
        return HumanEvalResult(
            task_id=problem.task_id,
            passed=passed,
            completion=completion,
            execution_time=exec_time,
            error_message=error,
        )
    
    def validate(self, num_problems: Optional[int] = None) -> Dict[str, float]:
        """Run HumanEval validation."""
        problems_to_eval = self.problems[:num_problems] if num_problems else self.problems
        
        logger.info(f"Evaluating {len(problems_to_eval)} HumanEval problems...")
        
        results = []
        for problem in tqdm(problems_to_eval, desc="HumanEval"):
            result = self.evaluate_problem(problem)
            results.append(result)
            self.results.append(result)
        
        # Calculate metrics
        num_passed = sum(1 for r in results if r.passed)
        pass_at_1 = num_passed / len(results) if results else 0.0
        
        # Calculate average execution time
        avg_exec_time = np.mean([r.execution_time for r in results])
        
        return {
            "humaneval_pass_at_1": pass_at_1,
            "humaneval_num_passed": num_passed,
            "humaneval_num_problems": len(results),
            "humaneval_avg_execution_time": avg_exec_time,
        }
    
    def calculate_pass_at_k(self, k: int = 1) -> float:
        """Calculate pass@k metric."""
        if not self.results:
            return 0.0
        
        # Group results by task_id
        task_results = {}
        for result in self.results:
            if result.task_id not in task_results:
                task_results[result.task_id] = []
            task_results[result.task_id].append(result.passed)
        
        # Calculate pass@k for each task
        pass_at_k_scores = []
        for task_id, results in task_results.items():
            n = len(results)
            c = sum(results)
            if n >= k:
                # Calculate pass@k using the formula from the paper
                pass_at_k = 1.0 - np.prod([1.0 - (c - i) / (n - i) for i in range(k)])
                pass_at_k_scores.append(pass_at_k)
        
        return np.mean(pass_at_k_scores) if pass_at_k_scores else 0.0
    
    def get_detailed_results(self) -> List[Dict]:
        """Get detailed results for analysis."""
        detailed = []
        for result in self.results:
            detailed.append({
                "task_id": result.task_id,
                "passed": result.passed,
                "execution_time": result.execution_time,
                "completion_preview": result.completion[:200] if result.completion else None,
                "error": result.error_message,
            })
        return detailed


def create_humaneval_validator(model, tokenizer, device: torch.device, **kwargs) -> HumanEvalValidator:
    """Factory function to create HumanEval validator."""
    return HumanEvalValidator(model, tokenizer, device, **kwargs)