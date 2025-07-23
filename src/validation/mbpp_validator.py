#!/usr/bin/env python3
"""
MBPP (Mostly Basic Python Problems) Validator

Evaluates models on the MBPP dataset:
- 974 crowd-sourced Python programming problems
- Designed to be solvable by entry-level programmers
- Tests basic programming skills and logic

Reference: https://github.com/google-research/google-research/tree/master/mbpp
"""

import ast
import json
import logging
import subprocess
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
class MBPPProblem:
    """Single MBPP problem."""
    task_id: int
    text: str  # Problem description
    code: str  # Canonical solution
    test_list: List[str]  # Test assertions
    test_setup_code: str = ""
    challenge_test_list: List[str] = None
    
    def get_prompt(self) -> str:
        """Get prompt for the model."""
        return f"""Write a Python function to solve the following problem:

{self.text}

def """


@dataclass
class MBPPResult:
    """Result of evaluating a single MBPP problem."""
    task_id: int
    passed_tests: int
    total_tests: int
    passed_challenge: bool
    completion: str
    execution_time: float
    error_message: Optional[str] = None


class MBPPValidator:
    """
    Validator for MBPP benchmark.
    
    Evaluates model's ability to solve basic Python programming problems.
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        device: torch.device,
        temperature: float = 0.8,
        max_length: int = 512,
        timeout: int = 5,
        use_challenge_tests: bool = False,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.temperature = temperature
        self.max_length = max_length
        self.timeout = timeout
        self.use_challenge_tests = use_challenge_tests
        
        # Load MBPP problems
        self.problems = self._load_mbpp_problems()
        
        # Metrics storage
        self.results = []
        
    def _load_mbpp_problems(self) -> List[MBPPProblem]:
        """Load MBPP problems."""
        # In production, load from the official dataset
        # For now, include example problems
        problems = [
            MBPPProblem(
                task_id=1,
                text="Write a function to find the minimum cost path to reach (m, n) from (0, 0) for the given cost matrix cost[][] and a position (m, n) in cost[][].",
                code="def min_cost(cost, m, n): \n    TC = [[0 for x in range(n+1)] for x in range(m+1)] \n    TC[0][0] = cost[0][0] \n    for i in range(1, m+1): \n        TC[i][0] = TC[i-1][0] + cost[i][0] \n    for j in range(1, n+1): \n        TC[0][j] = TC[0][j-1] + cost[0][j] \n    for i in range(1, m+1): \n        for j in range(1, n+1): \n            TC[i][j] = min(TC[i-1][j-1], TC[i-1][j], TC[i][j-1]) + cost[i][j] \n    return TC[m][n]",
                test_list=[
                    "assert min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8",
                    "assert min_cost([[2, 3, 4], [5, 9, 3], [2, 6, 4]], 2, 2) == 12",
                    "assert min_cost([[3, 4, 5], [6, 10, 4], [3, 7, 5]], 2, 2) == 16"
                ]
            ),
            MBPPProblem(
                task_id=2,
                text="Write a function to find the similar elements from the given two tuple lists.",
                code="def similar_elements(test_tup1, test_tup2):\n  res = tuple(set(test_tup1) & set(test_tup2))\n  return (res) ",
                test_list=[
                    "assert similar_elements((3, 4, 5, 6),(5, 7, 4, 10)) == (4, 5)",
                    "assert similar_elements((1, 2, 3, 4),(5, 4, 3, 7)) == (3, 4)",
                    "assert similar_elements((11, 12, 14, 13),(17, 15, 14, 13)) == (13, 14)"
                ]
            ),
            MBPPProblem(
                task_id=3,
                text="Write a python function to identify non-prime numbers.",
                code="def is_not_prime(n):\n    if n == 1:\n        return True\n    for i in range(2, n):\n        if n % i == 0:\n            return True\n    return False",
                test_list=[
                    "assert is_not_prime(2) == False",
                    "assert is_not_prime(10) == True",
                    "assert is_not_prime(35) == True",
                    "assert is_not_prime(37) == False"
                ]
            ),
            MBPPProblem(
                task_id=4,
                text="Write a function to find the largest integers from a given list of numbers using heap queue algorithm.",
                code="import heapq as hq\ndef heap_queue_largest(nums, n):\n  largest_nums = hq.nlargest(n, nums)\n  return largest_nums",
                test_list=[
                    "assert heap_queue_largest([25, 35, 22, 85, 14, 65, 75, 22, 58], 3) == [85, 75, 65]",
                    "assert heap_queue_largest([25, 35, 22, 85, 14, 65, 75, 22, 58], 2) == [85, 75]",
                    "assert heap_queue_largest([25, 35, 22, 85, 14, 65, 75, 22, 58], 5) == [85, 75, 65, 58, 35]"
                ]
            ),
        ]
        
        logger.info(f"Loaded {len(problems)} MBPP problems")
        return problems
    
    def generate_completion(self, problem: MBPPProblem) -> Tuple[str, float]:
        """Generate code completion for a problem."""
        start_time = time.time()
        
        # Prepare prompt
        prompt = problem.get_prompt()
        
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
        
        # Extract the completion
        completion = generated_text[len(prompt):]
        
        # Clean up the completion
        completion = self._clean_completion(completion)
        
        generation_time = time.time() - start_time
        return completion, generation_time
    
    def _clean_completion(self, completion: str) -> str:
        """Clean and extract the function implementation."""
        # Extract just the function definition
        lines = completion.split('\n')
        func_lines = []
        in_function = False
        indent_level = None
        
        for line in lines:
            # Look for function definition
            if line.strip().startswith('def ') or (not func_lines and line.strip()):
                in_function = True
                if not line.strip().startswith('def '):
                    line = 'def ' + line.strip()
            
            if in_function:
                # Track indentation
                if indent_level is None and line.strip() and len(line) > len(line.lstrip()):
                    indent_level = len(line) - len(line.lstrip())
                
                # Check if we've exited the function
                if indent_level is not None and line.strip():
                    current_indent = len(line) - len(line.lstrip())
                    if current_indent < indent_level and not line.strip().startswith('def'):
                        break
                
                func_lines.append(line)
                
                # Stop after complete function
                if line.strip() and not line.strip().endswith(':') and indent_level is not None:
                    next_line_idx = lines.index(line) + 1
                    if next_line_idx < len(lines):
                        next_line = lines[next_line_idx]
                        if next_line.strip() and (len(next_line) - len(next_line.lstrip())) <= 0:
                            break
        
        return '\n'.join(func_lines)
    
    def execute_tests(self, problem: MBPPProblem, completion: str) -> Tuple[int, int, bool, Optional[str]]:
        """Execute the completion against test cases."""
        passed_tests = 0
        total_tests = len(problem.test_list)
        passed_challenge = True
        error_message = None
        
        # Prepare the test code
        test_code = f"""
{problem.test_setup_code}
{completion}

# Run tests
"""
        
        # Execute each test
        for test in problem.test_list:
            full_test_code = test_code + f"\n{test}"
            
            try:
                result = subprocess.run(
                    ["python", "-c", full_test_code],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                )
                
                if result.returncode == 0:
                    passed_tests += 1
                else:
                    if error_message is None:
                        error_message = f"Test failed: {test}\nError: {result.stderr}"
                        
            except subprocess.TimeoutExpired:
                if error_message is None:
                    error_message = f"Timeout on test: {test}"
            except Exception as e:
                if error_message is None:
                    error_message = f"Exception on test: {test}\nError: {str(e)}"
        
        # Run challenge tests if available and requested
        if self.use_challenge_tests and problem.challenge_test_list:
            for test in problem.challenge_test_list:
                full_test_code = test_code + f"\n{test}"
                
                try:
                    result = subprocess.run(
                        ["python", "-c", full_test_code],
                        capture_output=True,
                        text=True,
                        timeout=self.timeout,
                    )
                    
                    if result.returncode != 0:
                        passed_challenge = False
                        
                except:
                    passed_challenge = False
        
        return passed_tests, total_tests, passed_challenge, error_message
    
    def evaluate_problem(self, problem: MBPPProblem) -> MBPPResult:
        """Evaluate a single problem."""
        # Generate completion
        completion, exec_time = self.generate_completion(problem)
        
        # Execute tests
        passed_tests, total_tests, passed_challenge, error = self.execute_tests(problem, completion)
        
        return MBPPResult(
            task_id=problem.task_id,
            passed_tests=passed_tests,
            total_tests=total_tests,
            passed_challenge=passed_challenge,
            completion=completion,
            execution_time=exec_time,
            error_message=error,
        )
    
    def validate(self, num_problems: Optional[int] = None) -> Dict[str, float]:
        """Run MBPP validation."""
        problems_to_eval = self.problems[:num_problems] if num_problems else self.problems
        
        logger.info(f"Evaluating {len(problems_to_eval)} MBPP problems...")
        
        results = []
        for problem in tqdm(problems_to_eval, desc="MBPP"):
            result = self.evaluate_problem(problem)
            results.append(result)
            self.results.append(result)
        
        # Calculate metrics
        fully_solved = sum(1 for r in results if r.passed_tests == r.total_tests)
        total_tests_passed = sum(r.passed_tests for r in results)
        total_tests = sum(r.total_tests for r in results)
        
        solve_rate = fully_solved / len(results) if results else 0.0
        test_pass_rate = total_tests_passed / total_tests if total_tests > 0 else 0.0
        
        # Challenge pass rate
        if self.use_challenge_tests:
            challenge_passed = sum(1 for r in results if r.passed_challenge)
            challenge_rate = challenge_passed / len(results) if results else 0.0
        else:
            challenge_rate = None
        
        # Average execution time
        avg_exec_time = np.mean([r.execution_time for r in results])
        
        metrics = {
            "mbpp_solve_rate": solve_rate,
            "mbpp_test_pass_rate": test_pass_rate,
            "mbpp_problems_solved": fully_solved,
            "mbpp_total_problems": len(results),
            "mbpp_avg_execution_time": avg_exec_time,
        }
        
        if challenge_rate is not None:
            metrics["mbpp_challenge_pass_rate"] = challenge_rate
        
        return metrics
    
    def get_detailed_results(self) -> List[Dict]:
        """Get detailed results for analysis."""
        detailed = []
        for result in self.results:
            detailed.append({
                "task_id": result.task_id,
                "passed_tests": result.passed_tests,
                "total_tests": result.total_tests,
                "solve_rate": result.passed_tests / result.total_tests if result.total_tests > 0 else 0,
                "passed_challenge": result.passed_challenge,
                "execution_time": result.execution_time,
                "completion_preview": result.completion[:200] if result.completion else None,
                "error": result.error_message,
            })
        return detailed


def create_mbpp_validator(model, tokenizer, device: torch.device, **kwargs) -> MBPPValidator:
    """Factory function to create MBPP validator."""
    return MBPPValidator(model, tokenizer, device, **kwargs)