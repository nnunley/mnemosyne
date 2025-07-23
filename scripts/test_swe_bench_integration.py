#!/usr/bin/env python3
"""
Test script for SWE-bench integration

Verifies that SWE-bench validation is properly integrated into the training pipeline.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import torch
from transformers import AutoTokenizer

from src.models.sedd_model import SEDDConfig, SEDDModel
from src.validation.swe_bench_validator import SWEBenchTask, create_swe_bench_validator


def test_swe_bench_validator():
    """Test basic SWE-bench validator functionality."""
    print("Testing SWE-bench validator...")
    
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
    
    # Create validator
    validator = create_swe_bench_validator(
        model=model,
        tokenizer=tokenizer,
        device=device,
        temperature=0.8,
        max_generation_length=256,
    )
    
    # Test with a single task
    test_task = SWEBenchTask(
        task_id="test-001",
        repo_name="test/repo",
        instance_id="test-instance",
        problem_statement="Write a function to calculate factorial",
        base_commit="abc123",
        test_patch="def test_factorial(): assert factorial(5) == 120",
        solution_patch="def factorial(n): return 1 if n <= 1 else n * factorial(n-1)",
        language="python",
        difficulty="easy",
    )
    
    # Generate solution
    print("Generating solution...")
    patch, gen_time = validator.generate_solution(test_task)
    print(f"Generated patch: {patch[:100]}...")
    print(f"Generation time: {gen_time:.2f}s")
    
    # Evaluate
    print("Evaluating solution...")
    result = validator.evaluate_solution(test_task, patch)
    print(f"Success: {result.success}")
    print(f"Solution quality: {result.solution_quality:.2f}")
    
    # Run full validation
    print("\nRunning full validation on 3 tasks...")
    metrics = validator.validate(num_tasks=3)
    
    print("\nValidation Results:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    
    print("\n✅ SWE-bench validator test passed!")


def test_integrated_training():
    """Test that SWE-bench is integrated into training."""
    print("\nTesting integrated training with SWE-bench...")
    
    from scripts.train_integrated_pipeline import IntegratedTrainingConfig, IntegratedModel, IntegratedTrainer
    
    # Create config with SWE-bench enabled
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
        enable_swe_bench_validation=True,
        swe_bench_tasks_per_eval=2,
        swe_bench_eval_frequency=1,  # Every eval for testing
        enable_ttrl=False,  # Disable for quick test
        enable_mercury_optimization=False,  # Disable for quick test
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create model and trainer
    model = IntegratedModel(config)
    trainer = IntegratedTrainer(config, model, device)
    
    # Verify SWE-bench validator was created
    assert trainer.swe_bench_validator is not None, "SWE-bench validator not initialized"
    
    # Test SWE-bench validation method
    print("Testing SWE-bench validation method...")
    swe_metrics = trainer.run_swe_bench_validation()
    
    print("SWE-bench metrics:")
    for key, value in swe_metrics.items():
        print(f"  {key}: {value}")
    
    print("\n✅ Integrated training test passed!")


def main():
    """Run all tests."""
    print("=" * 60)
    print("SWE-bench Integration Tests")
    print("=" * 60)
    
    # Test 1: Basic validator
    test_swe_bench_validator()
    
    # Test 2: Integration with training
    test_integrated_training()
    
    print("\n" + "=" * 60)
    print("All tests passed! ✅")
    print("SWE-bench validation is ready for use in training.")
    print("=" * 60)


if __name__ == "__main__":
    main()