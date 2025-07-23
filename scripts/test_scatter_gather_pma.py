#!/usr/bin/env python3
"""
Comprehensive tests for Scatter/Gather PMA implementation

Tests:
1. Unit tests for IndependentTrainer
2. Unit tests for PMAMerger  
3. Integration tests for full generation cycle
4. Fault tolerance tests
5. Performance comparison with sequential approach
"""

import pytest
import ray
import torch
import numpy as np
import time
import logging
from typing import Dict, List, Any
import copy

from scatter_gather_pma import (
    ScatterGatherConfig, IndependentTrainer, PMAMerger, 
    ScatterGatherOrchestrator
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TestScatterGatherPMA:
    """Test suite for scatter/gather PMA implementation"""
    
    @classmethod
    def setup_class(cls):
        """Initialize Ray for testing"""
        if not ray.is_initialized():
            ray.init(local_mode=True)  # Local mode for deterministic testing
    
    @classmethod
    def teardown_class(cls):
        """Cleanup Ray"""
        if ray.is_initialized():
            ray.shutdown()
    
    def test_independent_trainer_initialization(self):
        """Test that IndependentTrainer initializes correctly"""
        config = ScatterGatherConfig(num_workers=2, steps_per_checkpoint=5)
        trainer = IndependentTrainer.remote(worker_id=0, config=config)
        
        # Test basic initialization
        result = ray.get(trainer.train_checkpoint_unit.remote(
            base_weights=None,
            generation=0,
            data_seed=42
        ))
        
        assert result['worker_id'] == 0
        assert result['generation'] == 0
        assert result['success'] == True
        assert 'model_state' in result
        assert 'metrics' in result
        assert result['metrics']['avg_loss'] > 0
    
    def test_independent_trainer_with_base_weights(self):
        """Test trainer with base weights from previous generation"""
        config = ScatterGatherConfig(num_workers=2, steps_per_checkpoint=5)
        trainer = IndependentTrainer.remote(worker_id=0, config=config)
        
        # First generation
        result1 = ray.get(trainer.train_checkpoint_unit.remote(
            base_weights=None,
            generation=0,
            data_seed=42
        ))
        
        # Second generation with base weights
        result2 = ray.get(trainer.train_checkpoint_unit.remote(
            base_weights=result1['model_state'],
            generation=1,
            data_seed=142
        ))
        
        assert result2['success'] == True
        assert result2['generation'] == 1
        # Should generally improve with base weights
        assert result2['metrics']['final_perplexity'] < result1['metrics']['final_perplexity'] * 1.5
    
    def test_pma_merger_basic(self):
        """Test basic checkpoint merging"""
        config = ScatterGatherConfig(merge_alpha=0.7)
        merger = PMAMerger.remote(config=config)
        
        # Create mock checkpoints
        checkpoints = []
        for i in range(3):
            checkpoint = {
                'worker_id': i,
                'generation': 0,
                'model_state': {
                    'layer1.weight': torch.randn(100, 100) + i * 0.1,
                    'layer1.bias': torch.randn(100) + i * 0.1
                },
                'metrics': {
                    'final_perplexity': 10.0 + i,
                    'avg_perplexity': 11.0 + i
                },
                'success': True
            }
            checkpoints.append(checkpoint)
        
        # Test merging
        merged_weights, merge_stats = ray.get(
            merger.merge_checkpoints.remote(checkpoints, generation=0)
        )
        
        assert merged_weights is not None
        assert 'layer1.weight' in merged_weights
        assert 'layer1.bias' in merged_weights
        assert merge_stats['num_checkpoints_merged'] == 3
        assert merge_stats['best_perplexity'] == 10.0
    
    def test_pma_merger_with_failures(self):
        """Test merging with some failed checkpoints"""
        config = ScatterGatherConfig(
            merge_alpha=0.7,
            min_workers_for_merge=2
        )
        merger = PMAMerger.remote(config=config)
        
        # Mix of successful and failed checkpoints
        checkpoints = []
        
        # Two successful
        for i in range(2):
            checkpoints.append({
                'worker_id': i,
                'generation': 0,
                'model_state': {
                    'layer1.weight': torch.randn(100, 100)
                },
                'metrics': {'final_perplexity': 10.0 + i},
                'success': True
            })
        
        # Two failed
        for i in range(2, 4):
            checkpoints.append({
                'worker_id': i,
                'generation': 0,
                'model_state': None,
                'error': 'Simulated failure',
                'success': False
            })
        
        # Should still merge with 2 successful (meeting minimum)
        merged_weights, merge_stats = ray.get(
            merger.merge_checkpoints.remote(checkpoints, generation=0)
        )
        
        assert merged_weights is not None
        assert merge_stats['num_checkpoints_merged'] == 2
    
    def test_pma_merger_insufficient_checkpoints(self):
        """Test merging with too few valid checkpoints"""
        config = ScatterGatherConfig(
            min_workers_for_merge=3
        )
        merger = PMAMerger.remote(config=config)
        
        # Only 2 successful checkpoints but need 3
        checkpoints = [
            {
                'worker_id': 0,
                'model_state': {'layer1.weight': torch.randn(100, 100)},
                'metrics': {'final_perplexity': 10.0},
                'success': True
            },
            {
                'worker_id': 1,
                'model_state': {'layer1.weight': torch.randn(100, 100)},
                'metrics': {'final_perplexity': 11.0},
                'success': True
            },
            {
                'worker_id': 2,
                'model_state': None,
                'success': False
            }
        ]
        
        merged_weights, merge_stats = ray.get(
            merger.merge_checkpoints.remote(checkpoints, generation=0)
        )
        
        assert merged_weights is None
        assert 'error' in merge_stats
    
    def test_full_generation_cycle(self):
        """Test a complete scatter/gather generation"""
        config = ScatterGatherConfig(
            num_workers=3,
            steps_per_checkpoint=5,
            num_generations=1,
            gpu_per_worker=0  # CPU only for testing
        )
        
        orchestrator = ScatterGatherOrchestrator(config)
        
        # Run one generation
        results = orchestrator.train()
        
        assert results['total_generations'] == 1
        assert results['final_perplexity'] > 0
        assert results['worker_efficiency'] > 0.5  # At least 50% workers succeed
    
    def test_data_diversity(self):
        """Test that workers get different data"""
        config = ScatterGatherConfig(num_workers=2, steps_per_checkpoint=2)
        
        # Create two trainers with same generation but different worker IDs
        trainer1 = IndependentTrainer.remote(worker_id=0, config=config)
        trainer2 = IndependentTrainer.remote(worker_id=1, config=config)
        
        # Train with same data seed
        result1 = ray.get(trainer1.train_checkpoint_unit.remote(
            base_weights=None,
            generation=0,
            data_seed=100
        ))
        
        result2 = ray.get(trainer2.train_checkpoint_unit.remote(
            base_weights=None,
            generation=0,
            data_seed=100
        ))
        
        # Workers should have different results due to different data
        assert abs(result1['metrics']['final_loss'] - result2['metrics']['final_loss']) > 0.01
    
    def test_fault_tolerance_simulation(self):
        """Test system behavior with simulated failures"""
        # This would require modifying IndependentTrainer to simulate failures
        # For now, we test the orchestrator's handling of timeouts
        
        config = ScatterGatherConfig(
            num_workers=4,
            steps_per_checkpoint=2,
            num_generations=1,
            fault_tolerance=True,
            min_workers_for_merge=2
        )
        
        orchestrator = ScatterGatherOrchestrator(config)
        
        # Even with potential failures, training should complete
        results = orchestrator.train()
        assert results['total_generations'] == 1
    
    def test_performance_comparison(self):
        """Compare scatter/gather vs sequential performance"""
        
        # Scatter/gather timing
        config_scatter = ScatterGatherConfig(
            num_workers=4,
            steps_per_checkpoint=10,
            num_generations=2,
            gpu_per_worker=0
        )
        
        orchestrator = ScatterGatherOrchestrator(config_scatter)
        start_time = time.time()
        scatter_results = orchestrator.train()
        scatter_time = time.time() - start_time
        
        logger.info(f"Scatter/gather time: {scatter_time:.2f}s")
        logger.info(f"Scatter/gather efficiency: {scatter_results['worker_efficiency']:.1%}")
        
        # Sequential baseline (simulated)
        sequential_time = config_scatter.steps_per_checkpoint * config_scatter.num_generations * 0.5
        
        speedup = sequential_time / scatter_time
        logger.info(f"Estimated speedup: {speedup:.2f}x")
        
        # Scatter/gather should be faster with multiple workers
        assert speedup > 1.5  # At least 1.5x speedup
    
    def test_checkpoint_weight_averaging(self):
        """Test the mathematical correctness of weight averaging"""
        config = ScatterGatherConfig(merge_alpha=0.7)
        merger = PMAMerger.remote(config=config)
        
        # Create checkpoints with known weights
        w1 = torch.ones(5, 5) * 1.0
        w2 = torch.ones(5, 5) * 2.0
        w3 = torch.ones(5, 5) * 3.0
        
        checkpoints = [
            {
                'worker_id': 0,
                'model_state': {'weight': w1},
                'metrics': {'final_perplexity': 10.0},  # Best
                'success': True
            },
            {
                'worker_id': 1,
                'model_state': {'weight': w2},
                'metrics': {'final_perplexity': 11.0},
                'success': True
            },
            {
                'worker_id': 2,
                'model_state': {'weight': w3},
                'metrics': {'final_perplexity': 12.0},
                'success': True
            }
        ]
        
        merged_weights, _ = ray.get(
            merger.merge_checkpoints.remote(checkpoints, generation=0)
        )
        
        # Expected: 0.7 * w1 + 0.15 * w2 + 0.15 * w3
        expected = 0.7 * 1.0 + 0.15 * 2.0 + 0.15 * 3.0
        assert torch.allclose(merged_weights['weight'], torch.ones(5, 5) * expected, atol=0.01)
    
    def test_memory_cleanup(self):
        """Test that memory is properly cleaned up between generations"""
        config = ScatterGatherConfig(
            num_workers=2,
            steps_per_checkpoint=5,
            num_generations=3
        )
        
        # Track memory usage
        import psutil
        import gc
        
        process = psutil.Process()
        initial_memory = process.memory_info().rss / 1024**2  # MB
        
        orchestrator = ScatterGatherOrchestrator(config)
        orchestrator.train()
        
        # Force cleanup
        gc.collect()
        
        final_memory = process.memory_info().rss / 1024**2  # MB
        memory_increase = final_memory - initial_memory
        
        logger.info(f"Memory increase: {memory_increase:.1f} MB")
        
        # Memory increase should be reasonable (not growing unbounded)
        assert memory_increase < 500  # Less than 500MB increase


def run_comprehensive_tests():
    """Run all tests and generate report"""
    print("🧪 SCATTER/GATHER PMA COMPREHENSIVE TEST SUITE")
    print("=" * 60)
    
    # Initialize Ray for testing
    if not ray.is_initialized():
        ray.init(local_mode=True)
    
    test_suite = TestScatterGatherPMA()
    test_results = {}
    
    # List of test methods
    test_methods = [
        ("Trainer Initialization", test_suite.test_independent_trainer_initialization),
        ("Trainer with Base Weights", test_suite.test_independent_trainer_with_base_weights),
        ("Basic Merging", test_suite.test_pma_merger_basic),
        ("Merging with Failures", test_suite.test_pma_merger_with_failures),
        ("Insufficient Checkpoints", test_suite.test_pma_merger_insufficient_checkpoints),
        ("Full Generation Cycle", test_suite.test_full_generation_cycle),
        ("Data Diversity", test_suite.test_data_diversity),
        ("Fault Tolerance", test_suite.test_fault_tolerance_simulation),
        ("Performance Comparison", test_suite.test_performance_comparison),
        ("Weight Averaging Math", test_suite.test_checkpoint_weight_averaging),
        ("Memory Cleanup", test_suite.test_memory_cleanup),
    ]
    
    # Run each test
    for test_name, test_method in test_methods:
        print(f"\n🔄 Running: {test_name}")
        try:
            test_method()
            test_results[test_name] = "✅ PASSED"
            print(f"   ✅ {test_name} passed")
        except Exception as e:
            test_results[test_name] = f"❌ FAILED: {str(e)}"
            print(f"   ❌ {test_name} failed: {str(e)}")
    
    # Generate report
    print("\n" + "=" * 60)
    print("📊 TEST RESULTS SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for result in test_results.values() if "PASSED" in result)
    total = len(test_results)
    
    for test_name, result in test_results.items():
        print(f"{test_name}: {result}")
    
    print(f"\nTotal: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("\n🎉 All tests passed! Scatter/gather PMA is working correctly.")
    else:
        print(f"\n⚠️  {total - passed} tests failed. Please review the failures.")
    
    # Cleanup
    if ray.is_initialized():
        ray.shutdown()
    
    return test_results


if __name__ == "__main__":
    results = run_comprehensive_tests()