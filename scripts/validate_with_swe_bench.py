#!/usr/bin/env python3
"""
Integrated Validation Script with SWE-bench

Runs comprehensive validation including:
- Standard perplexity and loss metrics
- SWE-bench software engineering tasks
- Generation quality assessment
- Performance benchmarks
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import mlflow
import torch
from transformers import AutoTokenizer

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.sedd_model import SEDDConfig, SEDDModel
from src.validation.swe_bench_validator import create_swe_bench_validator
from scripts.validate_sedd import SEDDValidator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IntegratedValidator:
    """Runs all validation suites including SWE-bench."""
    
    def __init__(
        self,
        model,
        tokenizer,
        device: torch.device,
        enable_swe_bench: bool = True,
        enable_perplexity: bool = True,
        enable_generation: bool = True,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
        # Enable/disable different validation suites
        self.enable_swe_bench = enable_swe_bench
        self.enable_perplexity = enable_perplexity
        self.enable_generation = enable_generation
        
        # Initialize validators
        if self.enable_perplexity or self.enable_generation:
            self.sedd_validator = SEDDValidator(model, tokenizer, device)
        
        if self.enable_swe_bench:
            self.swe_bench_validator = create_swe_bench_validator(
                model, tokenizer, device,
                temperature=0.8,  # Lower temperature for code generation
                max_generation_length=2048,
            )
        
        self.all_metrics = {}
    
    def run_full_validation(
        self,
        checkpoint_path: Optional[str] = None,
        num_swe_bench_tasks: int = 10,
        log_to_mlflow: bool = True,
    ) -> Dict[str, float]:
        """Run complete validation suite."""
        logger.info("Starting integrated validation...")
        start_time = time.time()
        
        # Load checkpoint if provided
        if checkpoint_path:
            logger.info(f"Loading checkpoint from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            if "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.model.load_state_dict(checkpoint)
        
        # 1. Standard SEDD validation (perplexity, loss)
        if self.enable_perplexity:
            logger.info("\n=== Running perplexity validation ===")
            from torch.utils.data import DataLoader
            from src.data.exercism_dataset import ExercismDataset
            
            # Create validation dataset
            val_dataset = ExercismDataset(
                split="validation",
                max_length=512,
                tokenizer=self.tokenizer,
            )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=8,
                shuffle=False,
                num_workers=2,
            )
            
            # Run perplexity evaluation at different temperatures
            for temp in [0.8, 0.9, 1.0]:
                metrics = self.sedd_validator.compute_perplexity(val_loader, temperature=temp)
                for key, value in metrics.items():
                    self.all_metrics[f"{key}_temp_{temp}"] = value
        
        # 2. Generation quality validation
        if self.enable_generation:
            logger.info("\n=== Running generation validation ===")
            gen_metrics = self._validate_generation_quality()
            self.all_metrics.update(gen_metrics)
        
        # 3. SWE-bench validation
        if self.enable_swe_bench:
            logger.info("\n=== Running SWE-bench validation ===")
            swe_metrics = self.swe_bench_validator.validate(
                num_tasks=num_swe_bench_tasks,
                log_failures=True,
            )
            self.all_metrics.update(swe_metrics)
            
            # Get detailed language breakdown
            detailed_swe = self.swe_bench_validator.get_detailed_metrics()
            logger.info(f"SWE-bench language breakdown: {detailed_swe['language_breakdown']}")
        
        # 4. Calculate aggregate scores
        self._calculate_aggregate_scores()
        
        # Total validation time
        total_time = time.time() - start_time
        self.all_metrics["total_validation_time_seconds"] = total_time
        
        # Log to MLflow if enabled
        if log_to_mlflow:
            self._log_to_mlflow()
        
        # Print summary
        self._print_summary()
        
        return self.all_metrics
    
    def _validate_generation_quality(self) -> Dict[str, float]:
        """Validate generation quality with different prompts."""
        prompts = [
            "def fibonacci(n):",
            "class DataLoader:",
            "# Function to merge two sorted arrays",
            "import numpy as np\n\ndef matrix_multiply(",
        ]
        
        metrics = {
            "avg_generation_time": 0.0,
            "avg_tokens_per_second": 0.0,
            "generation_success_rate": 0.0,
        }
        
        successful_generations = 0
        total_time = 0.0
        total_tokens = 0
        
        for prompt in prompts:
            try:
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
                
                start_time = time.time()
                
                # Generate
                if hasattr(self.model, 'generate_optimized'):
                    outputs, gen_metrics = self.model.generate_optimized(
                        input_ids=inputs['input_ids'],
                        max_new_tokens=128,
                        temperature=0.9,
                        do_sample=True,
                    )
                    if "tokens_per_second" in gen_metrics:
                        metrics["avg_tokens_per_second"] += gen_metrics["tokens_per_second"]
                else:
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=128,
                        temperature=0.9,
                        do_sample=True,
                    )
                
                generation_time = time.time() - start_time
                total_time += generation_time
                
                # Decode and check
                generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                if len(generated) > len(prompt):
                    successful_generations += 1
                    total_tokens += len(outputs[0]) - len(inputs['input_ids'][0])
                
            except Exception as e:
                logger.warning(f"Generation failed for prompt: {prompt[:30]}... Error: {e}")
        
        num_prompts = len(prompts)
        metrics["avg_generation_time"] = total_time / num_prompts if num_prompts > 0 else 0
        metrics["generation_success_rate"] = successful_generations / num_prompts if num_prompts > 0 else 0
        
        if successful_generations > 0 and total_time > 0:
            metrics["avg_tokens_per_second"] = total_tokens / total_time
        
        return metrics
    
    def _calculate_aggregate_scores(self):
        """Calculate aggregate validation scores."""
        # Overall SWE-bench score (weighted)
        if "swe_bench_success_rate" in self.all_metrics:
            swe_score = (
                self.all_metrics["swe_bench_success_rate"] * 0.4 +
                self.all_metrics["swe_bench_test_pass_rate"] * 0.3 +
                self.all_metrics["swe_bench_avg_solution_quality"] * 0.3
            )
            self.all_metrics["swe_bench_overall_score"] = swe_score
        
        # Overall validation score
        scores = []
        
        # Perplexity score (lower is better, so invert)
        if "perplexity_temp_0.9" in self.all_metrics:
            ppl = self.all_metrics["perplexity_temp_0.9"]
            # Normalize perplexity to 0-1 score (assuming good range is 10-100)
            ppl_score = max(0, min(1, (100 - ppl) / 90))
            scores.append(ppl_score)
            self.all_metrics["perplexity_score"] = ppl_score
        
        # Generation score
        if "generation_success_rate" in self.all_metrics:
            scores.append(self.all_metrics["generation_success_rate"])
        
        # SWE-bench score
        if "swe_bench_overall_score" in self.all_metrics:
            scores.append(self.all_metrics["swe_bench_overall_score"])
        
        if scores:
            self.all_metrics["overall_validation_score"] = sum(scores) / len(scores)
    
    def _log_to_mlflow(self):
        """Log all metrics to MLflow."""
        try:
            # Log metrics
            for key, value in self.all_metrics.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(key, value)
            
            # Log SWE-bench detailed results if available
            if hasattr(self.swe_bench_validator, 'metrics'):
                mlflow.log_dict(
                    self.swe_bench_validator.metrics,
                    "swe_bench_detailed_metrics.json"
                )
            
            logger.info("Logged validation metrics to MLflow")
            
        except Exception as e:
            logger.warning(f"Failed to log to MLflow: {e}")
    
    def _print_summary(self):
        """Print validation summary."""
        print("\n" + "="*80)
        print("VALIDATION SUMMARY")
        print("="*80)
        
        # Perplexity results
        if "perplexity_temp_0.9" in self.all_metrics:
            print(f"\n📊 Perplexity Validation:")
            for temp in [0.8, 0.9, 1.0]:
                if f"perplexity_temp_{temp}" in self.all_metrics:
                    print(f"  Temperature {temp}: {self.all_metrics[f'perplexity_temp_{temp}']:.2f}")
        
        # Generation results
        if "generation_success_rate" in self.all_metrics:
            print(f"\n⚡ Generation Validation:")
            print(f"  Success Rate: {self.all_metrics['generation_success_rate']*100:.1f}%")
            print(f"  Avg Speed: {self.all_metrics['avg_tokens_per_second']:.1f} tokens/sec")
        
        # SWE-bench results
        if "swe_bench_success_rate" in self.all_metrics:
            print(f"\n🔧 SWE-bench Validation:")
            print(f"  Success Rate: {self.all_metrics['swe_bench_success_rate']*100:.1f}%")
            print(f"  Test Pass Rate: {self.all_metrics['swe_bench_test_pass_rate']*100:.1f}%")
            print(f"  Solution Quality: {self.all_metrics['swe_bench_avg_solution_quality']*100:.1f}%")
            print(f"  Tasks Evaluated: {self.all_metrics['swe_bench_total_tasks']}")
        
        # Overall score
        if "overall_validation_score" in self.all_metrics:
            print(f"\n🎯 Overall Validation Score: {self.all_metrics['overall_validation_score']*100:.1f}%")
        
        print(f"\n⏱️  Total Time: {self.all_metrics['total_validation_time_seconds']:.1f} seconds")
        print("="*80)
    
    def save_results(self, output_path: str):
        """Save all validation results."""
        output_data = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "metrics": self.all_metrics,
            "validation_config": {
                "enable_swe_bench": self.enable_swe_bench,
                "enable_perplexity": self.enable_perplexity,
                "enable_generation": self.enable_generation,
            },
        }
        
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        logger.info(f"Saved validation results to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Run integrated validation with SWE-bench")
    parser.add_argument("--checkpoint", type=str, help="Path to model checkpoint")
    parser.add_argument("--config", type=str, help="Path to model config")
    parser.add_argument("--num-swe-tasks", type=int, default=10, help="Number of SWE-bench tasks")
    parser.add_argument("--disable-swe-bench", action="store_true", help="Disable SWE-bench validation")
    parser.add_argument("--disable-perplexity", action="store_true", help="Disable perplexity validation")
    parser.add_argument("--disable-generation", action="store_true", help="Disable generation validation")
    parser.add_argument("--output", type=str, default="validation_results.json", help="Output file path")
    parser.add_argument("--mlflow", action="store_true", help="Log to MLflow")
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Load model
    if args.config:
        # Load from config
        import yaml
        with open(args.config, 'r') as f:
            config_dict = yaml.safe_load(f)
        config = SEDDConfig(**config_dict.get('sedd_config', {}))
    else:
        # Default config
        config = SEDDConfig(
            vocab_size=50257,
            hidden_size=768,
            num_layers=12,
            num_heads=12,
        )
    
    model = SEDDModel(config).to(device)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    # Create validator
    validator = IntegratedValidator(
        model=model,
        tokenizer=tokenizer,
        device=device,
        enable_swe_bench=not args.disable_swe_bench,
        enable_perplexity=not args.disable_perplexity,
        enable_generation=not args.disable_generation,
    )
    
    # Run validation
    metrics = validator.run_full_validation(
        checkpoint_path=args.checkpoint,
        num_swe_bench_tasks=args.num_swe_tasks,
        log_to_mlflow=args.mlflow,
    )
    
    # Save results
    validator.save_results(args.output)
    
    logger.info("Validation complete!")


if __name__ == "__main__":
    main()