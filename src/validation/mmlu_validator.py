#!/usr/bin/env python3
"""
MMLU (Massive Multitask Language Understanding) Validator

Evaluates models on 57 subjects across STEM, humanities, social sciences, and more:
- 15,908 multiple choice questions
- Tests general knowledge and problem solving
- Covers elementary to professional level difficulty

Reference: https://github.com/hendrycks/test
"""

import json
import logging
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class MMLUQuestion:
    """Single MMLU question."""

    subject: str
    question: str
    choices: List[str]
    answer: int  # 0-3 for A-D

    def get_prompt(self, include_few_shot: bool = True) -> str:
        """Get prompt for the question."""
        prompt = ""

        if include_few_shot:
            # Add few-shot examples (in production, use actual examples from dev set)
            prompt += "Answer the following multiple choice questions.\n\n"
            prompt += "Question: What is the capital of France?\n"
            prompt += "A) London\nB) Berlin\nC) Paris\nD) Madrid\n"
            prompt += "Answer: C\n\n"

        prompt += f"Question: {self.question}\n"
        for i, choice in enumerate(self.choices):
            prompt += f"{chr(65 + i)}) {choice}\n"
        prompt += "Answer: "

        return prompt

    def get_answer_letter(self) -> str:
        """Get answer as letter (A-D)."""
        return chr(65 + self.answer)


@dataclass
class MMLUResult:
    """Result of evaluating a single MMLU question."""

    subject: str
    question: str
    correct_answer: str
    predicted_answer: Optional[str]
    is_correct: bool
    confidence: Optional[float]
    execution_time: float
    response: str


class MMLUValidator:
    """
    Validator for MMLU benchmark.

    Evaluates model's broad knowledge across multiple subjects.
    """

    # Subject categories
    STEM_SUBJECTS = [
        "abstract_algebra",
        "anatomy",
        "astronomy",
        "biology",
        "chemistry",
        "computer_science",
        "electrical_engineering",
        "mathematics",
        "physics",
    ]

    HUMANITIES_SUBJECTS = [
        "formal_logic",
        "high_school_european_history",
        "high_school_us_history",
        "high_school_world_history",
        "international_law",
        "jurisprudence",
        "logical_fallacies",
        "moral_disputes",
        "moral_scenarios",
        "philosophy",
        "prehistory",
        "professional_law",
        "world_religions",
    ]

    SOCIAL_SCIENCES_SUBJECTS = [
        "econometrics",
        "high_school_geography",
        "high_school_government_and_politics",
        "high_school_macroeconomics",
        "high_school_microeconomics",
        "high_school_psychology",
        "human_sexuality",
        "professional_psychology",
        "public_relations",
        "security_studies",
        "sociology",
        "us_foreign_policy",
    ]

    OTHER_SUBJECTS = [
        "business_ethics",
        "clinical_knowledge",
        "college_medicine",
        "global_facts",
        "human_aging",
        "management",
        "marketing",
        "medical_genetics",
        "miscellaneous",
        "nutrition",
        "professional_accounting",
        "professional_medicine",
        "virology",
    ]

    def __init__(
        self,
        model,
        tokenizer,
        device: torch.device,
        use_few_shot: bool = True,
        num_few_shot: int = 5,
        temperature: float = 0.7,
        max_length: int = 10,  # Just need single letter
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.use_few_shot = use_few_shot
        self.num_few_shot = num_few_shot
        self.temperature = temperature
        self.max_length = max_length

        # Load MMLU questions
        self.questions = self._load_mmlu_questions()

        # Results storage
        self.results = []
        self.results_by_subject = defaultdict(list)

    def _load_mmlu_questions(self) -> List[MMLUQuestion]:
        """Load MMLU questions."""
        # In production, load from the official dataset
        # For now, include example questions from different subjects
        questions = [
            # STEM
            MMLUQuestion(
                subject="computer_science",
                question="Which of the following sorting algorithms has the best average-case time complexity?",
                choices=["Bubble Sort", "Quick Sort", "Selection Sort", "Insertion Sort"],
                answer=1,  # B) Quick Sort
            ),
            MMLUQuestion(
                subject="mathematics",
                question="What is the derivative of sin(x)?",
                choices=["cos(x)", "-cos(x)", "sin(x)", "-sin(x)"],
                answer=0,  # A) cos(x)
            ),
            MMLUQuestion(
                subject="physics",
                question="What is the speed of light in a vacuum?",
                choices=["3×10^6 m/s", "3×10^7 m/s", "3×10^8 m/s", "3×10^9 m/s"],
                answer=2,  # C) 3×10^8 m/s
            ),
            # Humanities
            MMLUQuestion(
                subject="world_religions",
                question="The Four Noble Truths are central to which religion?",
                choices=["Christianity", "Islam", "Buddhism", "Hinduism"],
                answer=2,  # C) Buddhism
            ),
            MMLUQuestion(
                subject="philosophy",
                question="Who wrote 'The Republic'?",
                choices=["Aristotle", "Plato", "Socrates", "Kant"],
                answer=1,  # B) Plato
            ),
            # Social Sciences
            MMLUQuestion(
                subject="high_school_psychology",
                question="Which part of the brain is primarily responsible for regulating emotions?",
                choices=["Cerebellum", "Frontal lobe", "Limbic system", "Occipital lobe"],
                answer=2,  # C) Limbic system
            ),
            MMLUQuestion(
                subject="sociology",
                question="Max Weber's concept of 'verstehen' refers to:",
                choices=[
                    "Social conflict",
                    "Understanding social behavior from the actor's point of view",
                    "Economic determinism",
                    "Cultural relativism",
                ],
                answer=1,  # B
            ),
            # Other
            MMLUQuestion(
                subject="medical_genetics",
                question="Which of the following is an autosomal dominant disorder?",
                choices=[
                    "Cystic fibrosis",
                    "Sickle cell anemia",
                    "Huntington's disease",
                    "Hemophilia A",
                ],
                answer=2,  # C) Huntington's disease
            ),
        ]

        logger.info(f"Loaded {len(questions)} MMLU questions")
        return questions

    def generate_answer(self, question: MMLUQuestion) -> Tuple[str, str, float]:
        """Generate answer for a question."""
        start_time = time.time()

        # Get prompt
        prompt = question.get_prompt(include_few_shot=self.use_few_shot)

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
            if hasattr(self.model, "generate_optimized"):
                outputs, _ = self.model.generate_optimized(
                    input_ids=inputs["input_ids"],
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
        response = generated_text[len(prompt) :]

        # Extract answer letter
        predicted_answer = self._extract_answer(response)

        generation_time = time.time() - start_time
        return predicted_answer, response, generation_time

    def _extract_answer(self, response: str) -> Optional[str]:
        """Extract answer letter from response."""
        # Clean response
        response = response.strip().upper()

        # Look for single letter A-D
        if response and response[0] in ["A", "B", "C", "D"]:
            return response[0]

        # Try to find letter with parentheses
        for letter in ["A", "B", "C", "D"]:
            if f"{letter})" in response or f"({letter})" in response or f"{letter}." in response:
                return letter

        # Look for the word form
        word_to_letter = {
            "FIRST": "A",
            "SECOND": "B",
            "THIRD": "C",
            "FOURTH": "D",
            "ONE": "A",
            "TWO": "B",
            "THREE": "C",
            "FOUR": "D",
        }
        for word, letter in word_to_letter.items():
            if word in response:
                return letter

        return None

    def evaluate_question(self, question: MMLUQuestion) -> MMLUResult:
        """Evaluate a single question."""
        # Generate answer
        predicted_answer, response, exec_time = self.generate_answer(question)

        # Get correct answer
        correct_answer = question.get_answer_letter()

        # Check correctness
        is_correct = predicted_answer == correct_answer if predicted_answer else False

        return MMLUResult(
            subject=question.subject,
            question=question.question,
            correct_answer=correct_answer,
            predicted_answer=predicted_answer,
            is_correct=is_correct,
            confidence=None,  # Could extract from logits if needed
            execution_time=exec_time,
            response=response,
        )

    def validate(
        self, num_questions: Optional[int] = None, subjects: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """Run MMLU validation."""
        # Filter questions by subject if specified
        if subjects:
            questions_to_eval = [q for q in self.questions if q.subject in subjects]
        else:
            questions_to_eval = self.questions

        # Limit number of questions if specified
        if num_questions:
            questions_to_eval = questions_to_eval[:num_questions]

        logger.info(f"Evaluating {len(questions_to_eval)} MMLU questions...")
        if subjects:
            logger.info(f"Subjects: {subjects}")

        results = []
        for question in tqdm(questions_to_eval, desc="MMLU"):
            result = self.evaluate_question(question)
            results.append(result)
            self.results.append(result)
            self.results_by_subject[result.subject].append(result)

        # Calculate overall metrics
        num_correct = sum(1 for r in results if r.is_correct)
        accuracy = num_correct / len(results) if results else 0.0

        # Calculate per-category accuracy
        category_accuracy = {}
        for category_name, category_subjects in [
            ("stem", self.STEM_SUBJECTS),
            ("humanities", self.HUMANITIES_SUBJECTS),
            ("social_sciences", self.SOCIAL_SCIENCES_SUBJECTS),
            ("other", self.OTHER_SUBJECTS),
        ]:
            category_results = [r for r in results if r.subject in category_subjects]
            if category_results:
                category_correct = sum(1 for r in category_results if r.is_correct)
                category_accuracy[category_name] = category_correct / len(category_results)

        # Average execution time
        avg_exec_time = np.mean([r.execution_time for r in results])

        # Response rate (how often we extracted a valid answer)
        response_rate = sum(1 for r in results if r.predicted_answer is not None) / len(results)

        metrics = {
            "mmlu_accuracy": accuracy,
            "mmlu_num_correct": num_correct,
            "mmlu_total_questions": len(results),
            "mmlu_response_rate": response_rate,
            "mmlu_avg_execution_time": avg_exec_time,
        }

        # Add category accuracies
        for category, acc in category_accuracy.items():
            metrics[f"mmlu_{category}_accuracy"] = acc

        # Add per-subject accuracy if we have enough data
        for subject, subject_results in self.results_by_subject.items():
            if len(subject_results) >= 5:  # Only report if we have enough samples
                subject_correct = sum(1 for r in subject_results if r.is_correct)
                subject_acc = subject_correct / len(subject_results)
                metrics[f"mmlu_{subject}_accuracy"] = subject_acc

        return metrics

    def get_detailed_results(self) -> List[Dict]:
        """Get detailed results for analysis."""
        detailed = []
        for result in self.results:
            detailed.append(
                {
                    "subject": result.subject,
                    "question": result.question[:100] + "..."
                    if len(result.question) > 100
                    else result.question,
                    "correct_answer": result.correct_answer,
                    "predicted_answer": result.predicted_answer,
                    "is_correct": result.is_correct,
                    "response": result.response,
                    "execution_time": result.execution_time,
                }
            )
        return detailed

    def analyze_by_subject(self) -> Dict[str, Dict]:
        """Analyze performance by subject."""
        analysis = {}

        for subject, results in self.results_by_subject.items():
            if not results:
                continue

            correct = sum(1 for r in results if r.is_correct)
            total = len(results)

            analysis[subject] = {
                "accuracy": correct / total if total > 0 else 0,
                "num_correct": correct,
                "num_total": total,
                "avg_execution_time": np.mean([r.execution_time for r in results]),
            }

        return analysis


def create_mmlu_validator(model, tokenizer, device: torch.device, **kwargs) -> MMLUValidator:
    """Factory function to create MMLU validator."""
    return MMLUValidator(model, tokenizer, device, **kwargs)
