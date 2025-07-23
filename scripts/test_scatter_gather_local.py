#!/usr/bin/env python3
"""
Quick local test of scatter/gather PMA implementation
"""

import ray
import logging
from scatter_gather_pma import ScatterGatherConfig, ScatterGatherOrchestrator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_local_scatter_gather():
    """Test scatter/gather locally with minimal configuration"""
    
    print("🧪 Initializing Ray in local mode...")
    
    # Initialize Ray in local mode for testing
    ray.init(local_mode=True, ignore_reinit_error=True, logging_level=logging.WARNING)
    
    try:
        # Minimal config for quick test
        config = ScatterGatherConfig(
            num_workers=2,              # Just 2 workers for quick test
            steps_per_checkpoint=5,     # Very short intervals
            num_generations=2,          # Just 2 generations (10 total steps)
            batch_size=2,
            sequence_length=32,
            gpu_per_worker=0,           # CPU only for local test
            experiment_name="test-scatter-gather-local"
        )
        
        print("🧪 Starting local scatter/gather test...")
        print(f"Config: {config.num_workers} workers, {config.num_generations} generations")
        
        # Run training
        orchestrator = ScatterGatherOrchestrator(config)
        results = orchestrator.train()
        
        print("\n📊 Training complete!")
        
        # Verify results
        assert results['total_generations'] == 2
        assert results['final_perplexity'] > 0
        assert results['worker_efficiency'] > 0.5
        
        print("✅ Local test passed!")
        print(f"Final perplexity: {results['final_perplexity']:.2f}")
        print(f"Worker efficiency: {results['worker_efficiency']:.1%}")
        print(f"Total time: {results['total_time']:.1f}s")
        
        return True
        
    except Exception as e:
        print(f"❌ Local test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        ray.shutdown()


if __name__ == "__main__":
    success = test_local_scatter_gather()
    exit(0 if success else 1)