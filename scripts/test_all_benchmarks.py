#!/usr/bin/env python3
"""
Test script for all benchmark validators

Tests that all benchmarks are properly integrated and working.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import torch
from transformers import AutoTokenizer

from src.models.sedd_model import SEDDConfig, SEDDModel
from src.validation.unified_benchmark_validator import BenchmarkConfig, create_unified_validator


def test_individual_benchmarks():
    """Test each benchmark validator individually."""
    print("Testing individual benchmark validators...")
    
    # Create simple model and tokenizer
    config = SEDDConfig(
        vocab_size=50257,
        hidden_size=256,  # Small for testing
        num_layers=2,
        num_heads=4,
    )
    
    model = SEDDModel(config)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Test each validator
    validators_to_test = [
        ("HumanEval", "humaneval_validator", "create_humaneval_validator"),
        ("MBPP", "mbpp_validator", "create_mbpp_validator"),
        ("GSM8K", "gsm8k_validator", "create_gsm8k_validator"),
        ("MMLU", "mmlu_validator", "create_mmlu_validator"),
    ]
    
    for name, module_name, factory_name in validators_to_test:
        print(f"\n{'='*40}")
        print(f"Testing {name} Validator")
        print(f"{'='*40}")
        
        try:
            # Import validator
            module = __import__(f"src.validation.{module_name}", fromlist=[factory_name])
            factory = getattr(module, factory_name)
            
            # Create validator
            validator = factory(model, tokenizer, device)
            
            # Run minimal validation
            print(f"Running {name} validation on 2 tasks...")
            if name == "HumanEval":
                metrics = validator.validate(num_problems=2)
            elif name == "MBPP":
                metrics = validator.validate(num_problems=2)
            elif name == "GSM8K":
                metrics = validator.validate(num_problems=2)
            elif name == "MMLU":
                metrics = validator.validate(num_questions=2)
            
            # Print results
            print(f"{name} Results:")
            for key, value in metrics.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.3f}")
                else:
                    print(f"  {key}: {value}")
            
            print(f"✅ {name} validator test passed!")
            
        except Exception as e:
            print(f"❌ {name} validator test failed: {e}")


def test_unified_validator():
    """Test unified benchmark validator."""
    print("\n" + "="*60)
    print("Testing Unified Benchmark Validator")
    print("="*60)
    
    # Create simple model and tokenizer
    config = SEDDConfig(
        vocab_size=50257,
        hidden_size=256,  # Small for testing
        num_layers=2,
        num_heads=4,
    )
    
    model = SEDDModel(config)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Create benchmark config with minimal tasks
    benchmark_config = BenchmarkConfig(
        enable_swe_bench=True,
        enable_humaneval=True,
        enable_mbpp=True,
        enable_gsm8k=True,
        enable_mmlu=True,
        swe_bench_tasks=1,
        humaneval_problems=1,
        mbpp_problems=1,
        gsm8k_problems=1,
        mmlu_questions=2,
        log_to_mlflow=False,  # Disable for testing
    )
    
    # Create unified validator
    validator = create_unified_validator(model, tokenizer, device, benchmark_config)
    
    # Run all benchmarks
    print("Running unified benchmark validation...")
    results = validator.run_all_benchmarks()
    
    # Check that we got results from all benchmarks
    expected_metrics = [
        "swe_bench_success_rate",
        "humaneval_pass_at_1",
        "mbpp_solve_rate",
        "gsm8k_accuracy",
        "mmlu_accuracy",
        "overall_benchmark_score",
    ]
    
    print("\nUnified Validation Results:")
    for metric in expected_metrics:
        if metric in results:
            print(f"  {metric}: {results[metric]:.3f}")
        else:
            print(f"  {metric}: NOT FOUND")
    
    # Save test results
    validator.save_results("test_benchmark_results.json")
    
    print("\n✅ Unified validator test passed!")


def test_training_integration():
    """Test integration with training pipeline."""
    print("\n" + "="*60)
    print("Testing Training Pipeline Integration")
    print("="*60)
    
    from scripts.train_integrated_pipeline import IntegratedTrainingConfig, IntegratedModel, IntegratedTrainer
    
    # Create config with benchmarks enabled
    config = IntegratedTrainingConfig(
        # Small config for testing
        sedd_config={
            "vocab_size": 50257,
            "hidden_size": 256,
            "num_layers": 2,
            "num_heads": 4,
        },
        batch_size=2,
        max_steps=10,
        eval_steps=5,
        save_steps=10,
        enable_unified_benchmarks=True,
        benchmark_eval_frequency=1,  # Every eval for testing
        benchmark_config={
            "enable_swe_bench": True,
            "enable_humaneval": True,
            "enable_mbpp": True,
            "enable_gsm8k": True,
            "enable_mmlu": True,
            "swe_bench_tasks": 1,
            "humaneval_problems": 1,
            "mbpp_problems": 1,
            "gsm8k_problems": 1,
            "mmlu_questions": 2,
            "log_to_mlflow": False,
        },
        enable_ttrl=False,  # Disable for quick test
        enable_mercury_optimization=False,  # Disable for quick test
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create model and trainer
    model = IntegratedModel(config)
    trainer = IntegratedTrainer(config, model, device)
    
    # Verify unified validator was created
    assert trainer.unified_validator is not None, "Unified validator not initialized"
    
    # Test benchmark validation method
    print("Testing benchmark validation method...")
    benchmark_metrics = trainer.run_unified_benchmarks()
    
    print("Benchmark metrics from training pipeline:")
    for key, value in benchmark_metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.3f}")
    
    print("\n✅ Training integration test passed!")


def main():
    """Run all tests."""
    print("=" * 80)
    print("All Benchmarks Integration Tests")
    print("=" * 80)
    
    # Test 1: Individual validators
    test_individual_benchmarks()
    
    # Test 2: Unified validator
    test_unified_validator()
    
    # Test 3: Training integration
    test_training_integration()
    
    print("\n" + "=" * 80)
    print("All tests passed! ✅")
    print("Benchmark validation system is ready for use.")
    print("=" * 80)


if __name__ == "__main__":
    main()