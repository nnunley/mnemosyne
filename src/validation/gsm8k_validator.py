#!/usr/bin/env python3
"""
GSM8K (Grade School Math 8K) Validator

Evaluates models on grade school math word problems:
- 8,500 high-quality grade school math problems
- Tests mathematical reasoning and problem-solving
- Chain-of-thought prompting often improves performance

Reference: https://github.com/openai/grade-school-math
"""

import json
import logging
import re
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
class GSM8KProblem:
    """Single GSM8K problem."""
    question: str
    answer: str
    
    def get_answer_number(self) -> float:
        """Extract numerical answer from the answer string."""
        # GSM8K answers are in format "#### {number}"
        match = re.search(r'#### ([\d,]+)', self.answer)
        if match:
            # Remove commas and convert to float
            return float(match.group(1).replace(',', ''))
        return None
    
    def get_cot_prompt(self) -> str:
        """Get chain-of-thought prompt."""
        return f"""Question: {self.question}

Let's solve this step by step.

"""
    
    def get_direct_prompt(self) -> str:
        """Get direct answer prompt."""
        return f"""Question: {self.question}

Answer: """


@dataclass
class GSM8KResult:
    """Result of evaluating a single GSM8K problem."""
    question: str
    correct_answer: float
    predicted_answer: Optional[float]
    is_correct: bool
    reasoning: str
    execution_time: float
    used_cot: bool
    error_message: Optional[str] = None


class GSM8KValidator:
    """
    Validator for GSM8K benchmark.
    
    Evaluates model's ability to solve grade school math problems.
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        device: torch.device,
        use_chain_of_thought: bool = True,
        temperature: float = 0.7,  # Lower temperature for math
        max_length: int = 512,
        tolerance: float = 1e-5,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.use_chain_of_thought = use_chain_of_thought
        self.temperature = temperature
        self.max_length = max_length
        self.tolerance = tolerance
        
        # Load GSM8K problems
        self.problems = self._load_gsm8k_problems()
        
        # Metrics storage
        self.results = []
        
    def _load_gsm8k_problems(self) -> List[GSM8KProblem]:
        """Load GSM8K problems."""
        # In production, load from the official dataset
        # For now, include example problems
        problems = [
            GSM8KProblem(
                question="Natalie's sister had 8 small diaries in her locker. Last summer she bought double the number of diaries she had and then lost 1/4 of what she had. How many diaries does Natalie's sister have now?",
                answer="Natalie's sister bought 8 × 2 = 16 diaries.\nSo she then had 8 + 16 = 24 diaries.\nAfterwards, she lost 24 × 1/4 = 6 diaries.\nSo, Natalie's sister now has 24 - 6 = 18 diaries.\n#### 18"
            ),
            GSM8KProblem(
                question="A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
                answer="It takes 2/2=1 bolt of white fiber\nSo the total amount of fabric is 2+1=3 bolts of fabric\n#### 3"
            ),
            GSM8KProblem(
                question="James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. How many total meters does he run a week?",
                answer="He runs 3*3=9 sprints a week\nSo he runs 9*60=540 meters a week\n#### 540"
            ),
            GSM8KProblem(
                question="Every day, Wendi feeds each of her chickens three cups of mixed chicken feed, containing seeds, mealworms and vegetables to help keep them healthy. She gives the chickens their feed in three separate meals. In the morning, she gives her flock of chickens 15 cups of feed. In the afternoon, she gives her chickens another 25 cups of feed. How many cups of feed does she need to give her chickens in the final meal of the day if the size of Wendi's flock is 20 chickens?",
                answer="Each chicken eats 3 cups of feed per day.\nFor 20 chickens, the total daily feed is 20 * 3 = 60 cups.\nIn the morning, she gives 15 cups.\nIn the afternoon, she gives 25 cups.\nSo far, she has given 15 + 25 = 40 cups.\nFor the final meal, she needs 60 - 40 = 20 cups.\n#### 20"
            ),
            GSM8KProblem(
                question="Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them?",
                answer="Every second glass costs 60/100 * 5 = $3.\nKylar buys 16 glasses, so there are 16 / 2 = 8 pairs of glasses.\nFor every pair, Kylar pays $5 + $3 = $8.\nSo in total Kylar pays 8 * $8 = $64.\n#### 64"
            ),
        ]
        
        logger.info(f"Loaded {len(problems)} GSM8K problems")
        return problems
    
    def generate_answer(self, problem: GSM8KProblem) -> Tuple[str, float]:
        """Generate answer for a math problem."""
        start_time = time.time()
        
        # Choose prompt based on CoT setting
        if self.use_chain_of_thought:
            prompt = problem.get_cot_prompt()
        else:
            prompt = problem.get_direct_prompt()
        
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
        
        # Extract the answer
        answer_text = generated_text[len(prompt):]
        
        generation_time = time.time() - start_time
        return answer_text, generation_time
    
    def extract_numerical_answer(self, text: str) -> Optional[float]:
        """Extract numerical answer from generated text."""
        # Try multiple patterns to extract the answer
        patterns = [
            r'####\s*([\d,]+)',  # GSM8K format
            r'answer is\s*([\d,]+)',  # Common pattern
            r'equals?\s*([\d,]+)',  # Common pattern
            r'=\s*([\d,]+)(?:\s|$)',  # After equals sign
            r'(?:total|result|sum|difference|product|quotient)(?:\s+is)?\s*:?\s*([\d,]+)',  # Common result patterns
            r'(?:^|\s)([\d,]+)(?:\s*$)',  # Last number in text
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                # Take the last match (often the final answer)
                try:
                    return float(matches[-1].replace(',', ''))
                except ValueError:
                    continue
        
        # Try to find any number at the end of the text
        numbers = re.findall(r'([\d,]+)', text)
        if numbers:
            try:
                return float(numbers[-1].replace(',', ''))
            except ValueError:
                pass
        
        return None
    
    def evaluate_problem(self, problem: GSM8KProblem) -> GSM8KResult:
        """Evaluate a single problem."""
        # Get correct answer
        correct_answer = problem.get_answer_number()
        if correct_answer is None:
            return GSM8KResult(
                question=problem.question,
                correct_answer=0,
                predicted_answer=None,
                is_correct=False,
                reasoning="",
                execution_time=0,
                used_cot=self.use_chain_of_thought,
                error_message="Could not parse correct answer",
            )
        
        # Generate answer
        answer_text, exec_time = self.generate_answer(problem)
        
        # Extract numerical answer
        predicted_answer = self.extract_numerical_answer(answer_text)
        
        # Check correctness
        is_correct = False
        if predicted_answer is not None:
            # Allow small tolerance for floating point comparison
            is_correct = abs(predicted_answer - correct_answer) < self.tolerance
        
        return GSM8KResult(
            question=problem.question,
            correct_answer=correct_answer,
            predicted_answer=predicted_answer,
            is_correct=is_correct,
            reasoning=answer_text,
            execution_time=exec_time,
            used_cot=self.use_chain_of_thought,
            error_message=None if predicted_answer is not None else "Could not extract numerical answer",
        )
    
    def validate(self, num_problems: Optional[int] = None) -> Dict[str, float]:
        """Run GSM8K validation."""
        problems_to_eval = self.problems[:num_problems] if num_problems else self.problems
        
        logger.info(f"Evaluating {len(problems_to_eval)} GSM8K problems...")
        logger.info(f"Using {'chain-of-thought' if self.use_chain_of_thought else 'direct'} prompting")
        
        results = []
        for problem in tqdm(problems_to_eval, desc="GSM8K"):
            result = self.evaluate_problem(problem)
            results.append(result)
            self.results.append(result)
        
        # Calculate metrics
        num_correct = sum(1 for r in results if r.is_correct)
        accuracy = num_correct / len(results) if results else 0.0
        
        # Calculate percentage of problems where we extracted a number
        num_extracted = sum(1 for r in results if r.predicted_answer is not None)
        extraction_rate = num_extracted / len(results) if results else 0.0
        
        # Average execution time
        avg_exec_time = np.mean([r.execution_time for r in results])
        
        # Calculate average reasoning length
        avg_reasoning_length = np.mean([len(r.reasoning.split()) for r in results])
        
        metrics = {
            "gsm8k_accuracy": accuracy,
            "gsm8k_num_correct": num_correct,
            "gsm8k_total_problems": len(results),
            "gsm8k_extraction_rate": extraction_rate,
            "gsm8k_avg_execution_time": avg_exec_time,
            "gsm8k_avg_reasoning_length": avg_reasoning_length,
            "gsm8k_used_cot": self.use_chain_of_thought,
        }
        
        return metrics
    
    def get_detailed_results(self) -> List[Dict]:
        """Get detailed results for analysis."""
        detailed = []
        for result in self.results:
            detailed.append({
                "question": result.question[:100] + "..." if len(result.question) > 100 else result.question,
                "correct_answer": result.correct_answer,
                "predicted_answer": result.predicted_answer,
                "is_correct": result.is_correct,
                "used_cot": result.used_cot,
                "reasoning_preview": result.reasoning[:200] + "..." if len(result.reasoning) > 200 else result.reasoning,
                "execution_time": result.execution_time,
                "error": result.error_message,
            })
        return detailed
    
    def analyze_errors(self) -> Dict[str, any]:
        """Analyze error patterns."""
        if not self.results:
            return {}
        
        errors = [r for r in self.results if not r.is_correct]
        
        # Categorize errors
        extraction_errors = [r for r in errors if r.predicted_answer is None]
        wrong_answer_errors = [r for r in errors if r.predicted_answer is not None]
        
        # Calculate error magnitudes for wrong answers
        error_magnitudes = []
        for r in wrong_answer_errors:
            if r.predicted_answer and r.correct_answer:
                magnitude = abs(r.predicted_answer - r.correct_answer) / r.correct_answer
                error_magnitudes.append(magnitude)
        
        return {
            "total_errors": len(errors),
            "extraction_errors": len(extraction_errors),
            "wrong_answer_errors": len(wrong_answer_errors),
            "avg_error_magnitude": np.mean(error_magnitudes) if error_magnitudes else 0,
            "median_error_magnitude": np.median(error_magnitudes) if error_magnitudes else 0,
        }


def create_gsm8k_validator(model, tokenizer, device: torch.device, **kwargs) -> GSM8KValidator:
    """Factory function to create GSM8K validator."""
    return GSM8KValidator(model, tokenizer, device, **kwargs)