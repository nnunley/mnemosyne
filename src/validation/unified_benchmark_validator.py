#!/usr/bin/env python3
"""
Unified Benchmark Validation System

Integrates multiple benchmarks for comprehensive model evaluation:
- SWE-bench: Software engineering tasks
- HumanEval: Code generation
- MBPP: Basic programming problems
- GSM8K: Grade school math
- MMLU: Multitask language understanding

Provides a single interface for running all benchmarks and tracking results.
"""

import json
import logging
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import mlflow
import numpy as np
import torch
from tqdm import tqdm

# Import all validators
from .swe_bench_validator import create_swe_bench_validator
from .humaneval_validator import create_humaneval_validator
from .mbpp_validator import create_mbpp_validator
from .gsm8k_validator import create_gsm8k_validator
from .mmlu_validator import create_mmlu_validator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class BenchmarkConfig:
    """Configuration for benchmark validation."""
    # Enable/disable benchmarks
    enable_swe_bench: bool = True
    enable_humaneval: bool = True
    enable_mbpp: bool = True
    enable_gsm8k: bool = True
    enable_mmlu: bool = True
    
    # Task counts per benchmark
    swe_bench_tasks: int = 5
    humaneval_problems: int = 10
    mbpp_problems: int = 10
    gsm8k_problems: int = 10
    mmlu_questions: int = 20
    
    # Benchmark-specific settings
    gsm8k_use_cot: bool = True
    mmlu_use_few_shot: bool = True
    
    # General settings
    temperature: float = 0.8
    max_generation_length: int = 512
    timeout: int = 5
    
    # MLflow settings
    log_to_mlflow: bool = True
    mlflow_nested_run: bool = True


class UnifiedBenchmarkValidator:
    """
    Unified validator that runs multiple benchmarks.
    
    Provides comprehensive evaluation across different capabilities:
    - Code generation (SWE-bench, HumanEval, MBPP)
    - Mathematical reasoning (GSM8K)
    - General knowledge (MMLU)
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        device: torch.device,
        config: Optional[BenchmarkConfig] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.config = config or BenchmarkConfig()
        
        # Initialize validators
        self.validators = {}
        self._initialize_validators()
        
        # Results storage
        self.all_results = {}
        self.benchmark_times = {}
        
    def _initialize_validators(self):
        """Initialize enabled validators."""
        if self.config.enable_swe_bench:
            self.validators['swe_bench'] = create_swe_bench_validator(
                self.model, self.tokenizer, self.device,
                temperature=self.config.temperature,
                max_generation_length=self.config.max_generation_length,
            )
            
        if self.config.enable_humaneval:
            self.validators['humaneval'] = create_humaneval_validator(
                self.model, self.tokenizer, self.device,
                temperature=self.config.temperature,
                max_length=self.config.max_generation_length,
                timeout=self.config.timeout,
            )
            
        if self.config.enable_mbpp:
            self.validators['mbpp'] = create_mbpp_validator(
                self.model, self.tokenizer, self.device,
                temperature=self.config.temperature,
                max_length=self.config.max_generation_length,
                timeout=self.config.timeout,
            )
            
        if self.config.enable_gsm8k:
            self.validators['gsm8k'] = create_gsm8k_validator(
                self.model, self.tokenizer, self.device,
                use_chain_of_thought=self.config.gsm8k_use_cot,
                temperature=self.config.temperature - 0.1,  # Lower temp for math
                max_length=self.config.max_generation_length,
            )
            
        if self.config.enable_mmlu:
            self.validators['mmlu'] = create_mmlu_validator(
                self.model, self.tokenizer, self.device,
                use_few_shot=self.config.mmlu_use_few_shot,
                temperature=self.config.temperature - 0.1,  # Lower temp for knowledge
                max_length=10,  # Just need letter answer
            )
        
        logger.info(f"Initialized {len(self.validators)} validators: {list(self.validators.keys())}")
    
    def run_single_benchmark(self, benchmark_name: str) -> Dict[str, float]:
        """Run a single benchmark."""
        if benchmark_name not in self.validators:
            logger.warning(f"Benchmark {benchmark_name} not enabled or not found")
            return {}
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Running {benchmark_name.upper()} Benchmark")
        logger.info(f"{'='*60}")
        
        start_time = time.time()
        
        try:
            if benchmark_name == 'swe_bench':
                results = self.validators[benchmark_name].validate(
                    num_tasks=self.config.swe_bench_tasks
                )
            elif benchmark_name == 'humaneval':
                results = self.validators[benchmark_name].validate(
                    num_problems=self.config.humaneval_problems
                )
            elif benchmark_name == 'mbpp':
                results = self.validators[benchmark_name].validate(
                    num_problems=self.config.mbpp_problems
                )
            elif benchmark_name == 'gsm8k':
                results = self.validators[benchmark_name].validate(
                    num_problems=self.config.gsm8k_problems
                )
            elif benchmark_name == 'mmlu':
                results = self.validators[benchmark_name].validate(
                    num_questions=self.config.mmlu_questions
                )
            else:
                results = {}
            
            # Add timing
            elapsed_time = time.time() - start_time
            results[f'{benchmark_name}_validation_time'] = elapsed_time
            self.benchmark_times[benchmark_name] = elapsed_time
            
            # Log key metrics
            self._log_benchmark_summary(benchmark_name, results)
            
            return results
            
        except Exception as e:
            logger.error(f"Error running {benchmark_name}: {str(e)}")
            return {f'{benchmark_name}_error': str(e)}
    
    def run_all_benchmarks(self) -> Dict[str, float]:
        """Run all enabled benchmarks."""
        logger.info("Starting unified benchmark validation...")
        total_start_time = time.time()
        
        # Start MLflow run if enabled
        if self.config.log_to_mlflow and self.config.mlflow_nested_run:
            mlflow.start_run(nested=True, run_name="unified_benchmarks")
        
        try:
            # Run each benchmark
            for benchmark_name in self.validators:
                benchmark_results = self.run_single_benchmark(benchmark_name)
                self.all_results.update(benchmark_results)
            
            # Calculate aggregate metrics
            aggregate_metrics = self._calculate_aggregate_metrics()
            self.all_results.update(aggregate_metrics)
            
            # Total time
            total_time = time.time() - total_start_time
            self.all_results['total_benchmark_time'] = total_time
            
            # Log to MLflow
            if self.config.log_to_mlflow:
                self._log_to_mlflow()
            
            # Print summary
            self._print_unified_summary()
            
            return self.all_results
            
        finally:
            if self.config.log_to_mlflow and self.config.mlflow_nested_run:
                mlflow.end_run()
    
    def _calculate_aggregate_metrics(self) -> Dict[str, float]:
        """Calculate aggregate metrics across benchmarks."""
        metrics = {}
        
        # Code generation composite score
        code_scores = []
        if 'swe_bench_success_rate' in self.all_results:
            code_scores.append(self.all_results['swe_bench_success_rate'])
        if 'humaneval_pass_at_1' in self.all_results:
            code_scores.append(self.all_results['humaneval_pass_at_1'])
        if 'mbpp_solve_rate' in self.all_results:
            code_scores.append(self.all_results['mbpp_solve_rate'])
        
        if code_scores:
            metrics['code_generation_avg_score'] = np.mean(code_scores)
        
        # Reasoning composite score
        reasoning_scores = []
        if 'gsm8k_accuracy' in self.all_results:
            reasoning_scores.append(self.all_results['gsm8k_accuracy'])
        if 'mmlu_accuracy' in self.all_results:
            reasoning_scores.append(self.all_results['mmlu_accuracy'])
        
        if reasoning_scores:
            metrics['reasoning_avg_score'] = np.mean(reasoning_scores)
        
        # Overall benchmark score
        all_scores = []
        score_keys = [
            'swe_bench_success_rate',
            'humaneval_pass_at_1',
            'mbpp_solve_rate',
            'gsm8k_accuracy',
            'mmlu_accuracy'
        ]
        
        for key in score_keys:
            if key in self.all_results:
                all_scores.append(self.all_results[key])
        
        if all_scores:
            metrics['overall_benchmark_score'] = np.mean(all_scores)
            metrics['benchmark_score_std'] = np.std(all_scores)
        
        # Count benchmarks run
        metrics['num_benchmarks_run'] = len(self.validators)
        
        return metrics
    
    def _log_benchmark_summary(self, benchmark_name: str, results: Dict[str, float]):
        """Log summary of benchmark results."""
        if benchmark_name == 'swe_bench':
            if 'swe_bench_success_rate' in results:
                logger.info(f"SWE-bench Success Rate: {results['swe_bench_success_rate']*100:.1f}%")
        
        elif benchmark_name == 'humaneval':
            if 'humaneval_pass_at_1' in results:
                logger.info(f"HumanEval Pass@1: {results['humaneval_pass_at_1']*100:.1f}%")
        
        elif benchmark_name == 'mbpp':
            if 'mbpp_solve_rate' in results:
                logger.info(f"MBPP Solve Rate: {results['mbpp_solve_rate']*100:.1f}%")
        
        elif benchmark_name == 'gsm8k':
            if 'gsm8k_accuracy' in results:
                logger.info(f"GSM8K Accuracy: {results['gsm8k_accuracy']*100:.1f}%")
        
        elif benchmark_name == 'mmlu':
            if 'mmlu_accuracy' in results:
                logger.info(f"MMLU Accuracy: {results['mmlu_accuracy']*100:.1f}%")
    
    def _log_to_mlflow(self):
        """Log results to MLflow."""
        try:
            # Log all metrics
            for key, value in self.all_results.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(key, value)
            
            # Log configuration
            mlflow.log_params({
                f"benchmark_config_{k}": v
                for k, v in asdict(self.config).items()
                if not k.startswith('_')
            })
            
            # Log detailed results as artifacts
            for benchmark_name, validator in self.validators.items():
                if hasattr(validator, 'get_detailed_results'):
                    detailed = validator.get_detailed_results()
                    if detailed:
                        artifact_path = f"benchmark_results/{benchmark_name}_detailed.json"
                        with open(artifact_path, 'w') as f:
                            json.dump(detailed, f, indent=2)
                        mlflow.log_artifact(artifact_path)
            
            logger.info("Logged benchmark results to MLflow")
            
        except Exception as e:
            logger.warning(f"Failed to log to MLflow: {e}")
    
    def _print_unified_summary(self):
        """Print unified summary of all benchmarks."""
        print("\n" + "="*80)
        print("UNIFIED BENCHMARK VALIDATION SUMMARY")
        print("="*80)
        
        # Code Generation Benchmarks
        print("\n📝 Code Generation Benchmarks:")
        if 'swe_bench_success_rate' in self.all_results:
            print(f"  SWE-bench: {self.all_results['swe_bench_success_rate']*100:.1f}% success rate")
        if 'humaneval_pass_at_1' in self.all_results:
            print(f"  HumanEval: {self.all_results['humaneval_pass_at_1']*100:.1f}% pass@1")
        if 'mbpp_solve_rate' in self.all_results:
            print(f"  MBPP: {self.all_results['mbpp_solve_rate']*100:.1f}% solve rate")
        
        # Reasoning Benchmarks
        print("\n🧠 Reasoning Benchmarks:")
        if 'gsm8k_accuracy' in self.all_results:
            print(f"  GSM8K: {self.all_results['gsm8k_accuracy']*100:.1f}% accuracy")
        if 'mmlu_accuracy' in self.all_results:
            print(f"  MMLU: {self.all_results['mmlu_accuracy']*100:.1f}% accuracy")
            # Show category breakdowns if available
            for category in ['stem', 'humanities', 'social_sciences', 'other']:
                key = f'mmlu_{category}_accuracy'
                if key in self.all_results:
                    print(f"    - {category}: {self.all_results[key]*100:.1f}%")
        
        # Aggregate Scores
        print("\n📊 Aggregate Scores:")
        if 'code_generation_avg_score' in self.all_results:
            print(f"  Code Generation Average: {self.all_results['code_generation_avg_score']*100:.1f}%")
        if 'reasoning_avg_score' in self.all_results:
            print(f"  Reasoning Average: {self.all_results['reasoning_avg_score']*100:.1f}%")
        if 'overall_benchmark_score' in self.all_results:
            print(f"  Overall Score: {self.all_results['overall_benchmark_score']*100:.1f}% ± {self.all_results.get('benchmark_score_std', 0)*100:.1f}%")
        
        # Timing
        print(f"\n⏱️  Total Time: {self.all_results.get('total_benchmark_time', 0):.1f} seconds")
        if self.benchmark_times:
            print("  Breakdown:")
            for benchmark, time_taken in self.benchmark_times.items():
                print(f"    - {benchmark}: {time_taken:.1f}s")
        
        print("="*80)
    
    def save_results(self, output_path: str):
        """Save all results to file."""
        output_data = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": asdict(self.config),
            "results": self.all_results,
            "benchmark_times": self.benchmark_times,
        }
        
        # Add detailed results from each validator
        detailed_results = {}
        for benchmark_name, validator in self.validators.items():
            if hasattr(validator, 'get_detailed_results'):
                detailed = validator.get_detailed_results()
                if detailed:
                    detailed_results[benchmark_name] = detailed
        
        if detailed_results:
            output_data["detailed_results"] = detailed_results
        
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        logger.info(f"Saved unified benchmark results to {output_path}")
    
    def get_benchmark_comparison(self) -> Dict[str, Dict]:
        """Get comparison of benchmark performance."""
        comparison = {}
        
        benchmarks = [
            ('swe_bench', 'swe_bench_success_rate', 'Software Engineering'),
            ('humaneval', 'humaneval_pass_at_1', 'Code Generation'),
            ('mbpp', 'mbpp_solve_rate', 'Basic Programming'),
            ('gsm8k', 'gsm8k_accuracy', 'Math Reasoning'),
            ('mmlu', 'mmlu_accuracy', 'General Knowledge'),
        ]
        
        for benchmark_key, metric_key, display_name in benchmarks:
            if metric_key in self.all_results:
                comparison[benchmark_key] = {
                    'display_name': display_name,
                    'score': self.all_results[metric_key],
                    'percentile': self._estimate_percentile(benchmark_key, self.all_results[metric_key]),
                }
        
        return comparison
    
    def _estimate_percentile(self, benchmark: str, score: float) -> Optional[float]:
        """Estimate percentile based on typical scores (rough estimates)."""
        # These are rough estimates based on typical model performance
        percentile_tables = {
            'swe_bench': [(0.0, 0), (0.05, 25), (0.15, 50), (0.30, 75), (0.50, 90), (0.70, 95)],
            'humaneval': [(0.0, 0), (0.10, 25), (0.30, 50), (0.50, 75), (0.70, 90), (0.85, 95)],
            'mbpp': [(0.0, 0), (0.20, 25), (0.40, 50), (0.60, 75), (0.75, 90), (0.85, 95)],
            'gsm8k': [(0.0, 0), (0.10, 25), (0.30, 50), (0.50, 75), (0.70, 90), (0.85, 95)],
            'mmlu': [(0.0, 0), (0.25, 25), (0.40, 50), (0.55, 75), (0.70, 90), (0.85, 95)],
        }
        
        if benchmark not in percentile_tables:
            return None
        
        table = percentile_tables[benchmark]
        for i, (threshold, percentile) in enumerate(table):
            if score <= threshold:
                if i == 0:
                    return percentile
                # Linear interpolation
                prev_threshold, prev_percentile = table[i-1]
                ratio = (score - prev_threshold) / (threshold - prev_threshold)
                return prev_percentile + ratio * (percentile - prev_percentile)
        
        return 95  # Above highest threshold


def create_unified_validator(
    model,
    tokenizer,
    device: torch.device,
    config: Optional[BenchmarkConfig] = None
) -> UnifiedBenchmarkValidator:
    """Factory function to create unified benchmark validator."""
    return UnifiedBenchmarkValidator(model, tokenizer, device, config)