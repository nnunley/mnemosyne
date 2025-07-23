#!/usr/bin/env python3
"""
SWE-bench Validation Module

Evaluates models on software engineering tasks from SWE-bench:
- Code generation and completion
- Bug fixing and debugging
- Code understanding and documentation
- Software engineering problem solving

Reference: https://github.com/princeton-nlp/SWE-bench
"""

import json
import logging
import os
import re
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
class SWEBenchTask:
    """Single SWE-bench task."""
    task_id: str
    repo_name: str
    instance_id: str
    problem_statement: str
    base_commit: str
    test_patch: str
    solution_patch: str
    language: str = "python"
    difficulty: str = "medium"
    
    def to_prompt(self) -> str:
        """Convert task to model prompt."""
        return f"""Repository: {self.repo_name}
Problem Statement:
{self.problem_statement}

Base Commit: {self.base_commit}

Please provide a solution that fixes this issue.
"""


@dataclass
class SWEBenchResult:
    """Result of evaluating a single SWE-bench task."""
    task_id: str
    instance_id: str
    success: bool
    tests_passed: int
    total_tests: int
    generation_time: float
    solution_quality: float  # 0-1 score
    error_message: Optional[str] = None
    generated_patch: Optional[str] = None


class SWEBenchValidator:
    """
    Validator for SWE-bench software engineering tasks.
    
    Evaluates model performance on:
    - Code generation accuracy
    - Bug fixing capability
    - Test passing rate
    - Solution quality metrics
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        device: torch.device,
        cache_dir: str = "~/.cache/swe-bench",
        max_generation_length: int = 2048,
        temperature: float = 0.8,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.cache_dir = Path(cache_dir).expanduser()
        self.max_generation_length = max_generation_length
        self.temperature = temperature
        
        # Create cache directory
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # SWE-bench specific metrics
        self.metrics = {
            "total_tasks": 0,
            "successful_tasks": 0,
            "test_pass_rate": 0.0,
            "avg_generation_time": 0.0,
            "avg_solution_quality": 0.0,
            "language_breakdown": {},
        }
    
    def load_swe_bench_tasks(
        self,
        subset: str = "lite",  # lite, full, or custom
        num_tasks: Optional[int] = None,
    ) -> List[SWEBenchTask]:
        """Load SWE-bench tasks from dataset."""
        tasks = []
        
        # Example tasks for testing (in production, load from actual SWE-bench dataset)
        example_tasks = [
            SWEBenchTask(
                task_id="swe-bench-001",
                repo_name="django/django",
                instance_id="django__django-11049",
                problem_statement="""
The current implementation of the save() method doesn't properly handle 
the case where a model instance has a custom primary key that conflicts 
with an existing record. The method should update the existing record 
instead of raising an IntegrityError.
""",
                base_commit="abc123",
                test_patch="""
def test_save_with_duplicate_pk():
    obj1 = MyModel(pk=1, name="First")
    obj1.save()
    
    obj2 = MyModel(pk=1, name="Second")
    obj2.save()  # Should update, not error
    
    assert MyModel.objects.get(pk=1).name == "Second"
""",
                solution_patch="""
def save(self, force_insert=False, force_update=False, using=None, update_fields=None):
    if self.pk and not force_insert:
        # Check if object with this PK exists
        if self.__class__.objects.filter(pk=self.pk).exists():
            force_update = True
    
    super().save(force_insert=force_insert, force_update=force_update, using=using, update_fields=update_fields)
""",
                language="python",
                difficulty="medium",
            ),
            SWEBenchTask(
                task_id="swe-bench-002",
                repo_name="numpy/numpy",
                instance_id="numpy__numpy-15353",
                problem_statement="""
The np.unique() function with return_counts=True is returning incorrect 
counts for NaN values. All NaN values should be treated as the same 
unique value, but currently each NaN is counted separately.
""",
                base_commit="def456",
                test_patch="""
def test_unique_nan_counts():
    arr = np.array([1, 2, np.nan, 3, np.nan, 2, 1, np.nan])
    unique, counts = np.unique(arr, return_counts=True)
    
    # Should have 4 unique values: 1, 2, 3, nan
    assert len(unique) == 4
    # NaN should have count of 3
    nan_idx = np.where(np.isnan(unique))[0][0]
    assert counts[nan_idx] == 3
""",
                solution_patch="""
def unique(ar, return_index=False, return_inverse=False, return_counts=False, axis=None):
    # ... existing code ...
    
    # Special handling for NaN values
    if ar.dtype.kind in 'fc':  # float or complex
        nan_mask = np.isnan(ar)
        if nan_mask.any():
            # Replace all NaNs with a single sentinel value
            ar = ar.copy()
            ar[nan_mask] = np.nan
    
    # ... rest of the function ...
""",
                language="python",
                difficulty="easy",
            ),
        ]
        
        # In production, load from actual SWE-bench dataset
        # This is a placeholder implementation
        if subset == "custom":
            tasks = example_tasks
        else:
            # Would load from HuggingFace datasets or local cache
            logger.info(f"Loading SWE-bench {subset} subset...")
            tasks = example_tasks  # Placeholder
        
        if num_tasks:
            tasks = tasks[:num_tasks]
        
        logger.info(f"Loaded {len(tasks)} SWE-bench tasks")
        return tasks
    
    def generate_solution(self, task: SWEBenchTask) -> Tuple[str, float]:
        """Generate solution for a single SWE-bench task."""
        start_time = time.time()
        
        # Prepare prompt
        prompt = task.to_prompt()
        
        # Add instruction for patch generation
        prompt += "\n\nGenerate a patch that fixes this issue. Format your response as a unified diff patch.\n"
        
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
        ).to(self.device)
        
        # Generate solution
        self.model.eval()
        with torch.no_grad():
            # Check if model has generate_optimized method
            if hasattr(self.model, 'generate_optimized'):
                outputs, gen_metrics = self.model.generate_optimized(
                    input_ids=inputs['input_ids'],
                    max_new_tokens=self.max_generation_length,
                    temperature=self.temperature,
                    do_sample=True,
                    top_p=0.95,
                )
            else:
                # Fallback to standard generation
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_generation_length,
                    temperature=self.temperature,
                    do_sample=True,
                    top_p=0.95,
                )
        
        # Decode solution
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract patch from generated text
        patch = self._extract_patch(generated_text)
        
        generation_time = time.time() - start_time
        return patch, generation_time
    
    def _extract_patch(self, generated_text: str) -> str:
        """Extract patch from generated text."""
        # Look for code blocks or diff format
        code_block_pattern = r"```(?:python|diff)?\n(.*?)\n```"
        diff_pattern = r"((?:---|\+\+\+|@@).*?)(?=\n(?:---|\+\+\+|@@)|$)"
        
        # Try code block first
        code_match = re.search(code_block_pattern, generated_text, re.DOTALL)
        if code_match:
            return code_match.group(1).strip()
        
        # Try diff format
        diff_matches = re.findall(diff_pattern, generated_text, re.DOTALL | re.MULTILINE)
        if diff_matches:
            return "\n".join(diff_matches)
        
        # Return the generated text after the prompt
        # This is a simple heuristic - in production, use more sophisticated extraction
        lines = generated_text.split('\n')
        for i, line in enumerate(lines):
            if "Generate a patch" in line:
                return '\n'.join(lines[i+1:]).strip()
        
        return generated_text.strip()
    
    def evaluate_solution(
        self,
        task: SWEBenchTask,
        generated_patch: str,
    ) -> SWEBenchResult:
        """Evaluate generated solution against test cases."""
        # In production, this would:
        # 1. Apply the patch to the repository at base_commit
        # 2. Run the test cases
        # 3. Check if tests pass
        
        # For now, we'll do a simplified evaluation
        tests_passed = 0
        total_tests = 1
        
        # Check if generated patch is non-empty
        if not generated_patch or len(generated_patch.strip()) < 10:
            return SWEBenchResult(
                task_id=task.task_id,
                instance_id=task.instance_id,
                success=False,
                tests_passed=0,
                total_tests=total_tests,
                generation_time=0.0,
                solution_quality=0.0,
                error_message="Generated patch is empty or too short",
                generated_patch=generated_patch,
            )
        
        # Simple heuristic: check if key elements from solution are present
        solution_quality = 0.0
        
        # Check for relevant keywords/patterns
        if task.language == "python":
            # Check for function definitions, class methods, etc.
            if "def " in generated_patch or "class " in generated_patch:
                solution_quality += 0.3
            
            # Check for relevant variable names or concepts from problem
            problem_words = set(task.problem_statement.lower().split())
            patch_words = set(generated_patch.lower().split())
            overlap = len(problem_words & patch_words) / len(problem_words)
            solution_quality += 0.3 * min(overlap, 1.0)
            
            # Check for proper Python syntax indicators
            if any(keyword in generated_patch for keyword in ["if ", "for ", "while ", "return"]):
                solution_quality += 0.2
            
            # Check for error handling
            if any(keyword in generated_patch for keyword in ["try:", "except", "raise"]):
                solution_quality += 0.2
        
        # Determine success (simplified - in production, run actual tests)
        success = solution_quality >= 0.5
        if success:
            tests_passed = 1
        
        return SWEBenchResult(
            task_id=task.task_id,
            instance_id=task.instance_id,
            success=success,
            tests_passed=tests_passed,
            total_tests=total_tests,
            generation_time=0.0,  # Will be set by caller
            solution_quality=solution_quality,
            generated_patch=generated_patch,
        )
    
    def validate(
        self,
        tasks: Optional[List[SWEBenchTask]] = None,
        num_tasks: int = 10,
        log_failures: bool = True,
    ) -> Dict[str, float]:
        """Run SWE-bench validation."""
        if tasks is None:
            tasks = self.load_swe_bench_tasks(subset="custom", num_tasks=num_tasks)
        
        results = []
        
        logger.info(f"Running SWE-bench validation on {len(tasks)} tasks...")
        
        for task in tqdm(tasks, desc="SWE-bench validation"):
            try:
                # Generate solution
                generated_patch, generation_time = self.generate_solution(task)
                
                # Evaluate solution
                result = self.evaluate_solution(task, generated_patch)
                result.generation_time = generation_time
                
                results.append(result)
                
                # Update language breakdown
                if task.language not in self.metrics["language_breakdown"]:
                    self.metrics["language_breakdown"][task.language] = {
                        "total": 0,
                        "passed": 0,
                    }
                
                self.metrics["language_breakdown"][task.language]["total"] += 1
                if result.success:
                    self.metrics["language_breakdown"][task.language]["passed"] += 1
                
                # Log failures if requested
                if log_failures and not result.success:
                    logger.warning(
                        f"Task {task.task_id} failed: {result.error_message}\n"
                        f"Generated patch:\n{result.generated_patch[:200]}..."
                    )
                
            except Exception as e:
                logger.error(f"Error processing task {task.task_id}: {str(e)}")
                results.append(
                    SWEBenchResult(
                        task_id=task.task_id,
                        instance_id=task.instance_id,
                        success=False,
                        tests_passed=0,
                        total_tests=1,
                        generation_time=0.0,
                        solution_quality=0.0,
                        error_message=str(e),
                    )
                )
        
        # Calculate aggregate metrics
        self.metrics["total_tasks"] = len(results)
        self.metrics["successful_tasks"] = sum(1 for r in results if r.success)
        self.metrics["test_pass_rate"] = sum(r.tests_passed for r in results) / max(
            sum(r.total_tests for r in results), 1
        )
        self.metrics["avg_generation_time"] = np.mean([r.generation_time for r in results])
        self.metrics["avg_solution_quality"] = np.mean([r.solution_quality for r in results])
        
        # Calculate success rate
        success_rate = (
            self.metrics["successful_tasks"] / self.metrics["total_tasks"]
            if self.metrics["total_tasks"] > 0
            else 0.0
        )
        
        return {
            "swe_bench_success_rate": success_rate,
            "swe_bench_test_pass_rate": self.metrics["test_pass_rate"],
            "swe_bench_avg_generation_time": self.metrics["avg_generation_time"],
            "swe_bench_avg_solution_quality": self.metrics["avg_solution_quality"],
            "swe_bench_total_tasks": self.metrics["total_tasks"],
            "swe_bench_successful_tasks": self.metrics["successful_tasks"],
        }
    
    def get_detailed_metrics(self) -> Dict:
        """Get detailed metrics including language breakdown."""
        return self.metrics
    
    def save_results(self, results: List[SWEBenchResult], output_path: str):
        """Save detailed results to file."""
        output_data = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_info": {
                "temperature": self.temperature,
                "max_generation_length": self.max_generation_length,
            },
            "aggregate_metrics": self.metrics,
            "individual_results": [
                {
                    "task_id": r.task_id,
                    "instance_id": r.instance_id,
                    "success": r.success,
                    "tests_passed": r.tests_passed,
                    "total_tests": r.total_tests,
                    "generation_time": r.generation_time,
                    "solution_quality": r.solution_quality,
                    "error_message": r.error_message,
                    "generated_patch_preview": r.generated_patch[:500] if r.generated_patch else None,
                }
                for r in results
            ],
        }
        
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        logger.info(f"Saved SWE-bench results to {output_path}")


def create_swe_bench_validator(model, tokenizer, device: torch.device, **kwargs) -> SWEBenchValidator:
    """Factory function to create SWE-bench validator."""
    return SWEBenchValidator(model, tokenizer, device, **kwargs)