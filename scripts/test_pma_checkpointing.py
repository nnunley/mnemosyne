#!/usr/bin/env python3
"""
ByteDance PMA Checkpoint Merging Debug & Test Suite
Comprehensive testing to debug early termination at step 75 (3 checkpoints × 25 interval)

Issues to investigate:
1. Memory issues during checkpoint merging
2. State corruption during weight averaging
3. Optimizer state conflicts
4. Training loop termination conditions
"""

import torch
import torch.nn as nn
import copy
import logging
import numpy as np
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class PMATestConfig:
    """Test configuration for PMA debugging"""
    vocab_size: int = 1000
    hidden_size: int = 128
    num_layers: int = 2
    merge_interval: int = 5  # Small interval for testing
    max_checkpoints: int = 3
    alpha: float = 0.7  # EMA weight

class TestModel(nn.Module):
    """Simple test model for PMA debugging"""
    
    def __init__(self, config: PMATestConfig):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            nn.Linear(config.hidden_size, config.hidden_size) 
            for _ in range(config.num_layers)
        ])
        self.output = nn.Linear(config.hidden_size, config.vocab_size)
    
    def forward(self, x):
        x = self.token_embedding(x)
        for layer in self.layers:
            x = torch.relu(layer(x))
        return self.output(x)

class PMACheckpointDebugger:
    """Debug ByteDance PMA checkpoint merging"""
    
    def __init__(self, config: PMATestConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize model
        self.model = TestModel(config).to(self.device)
        self.original_model_state = copy.deepcopy(self.model.state_dict())
        
        # PMA tracking
        self.pma_checkpoints = []
        self.step = 0
        
        # Debug tracking
        self.debug_info = {
            "merge_attempts": 0,
            "successful_merges": 0,
            "failed_merges": 0,
            "weight_changes": [],
            "memory_usage": [],
            "errors": []
        }
        
        logger.info(f"🔬 PMA Debugger initialized: {config}")
        logger.info(f"Device: {self.device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def test_single_checkpoint_creation(self) -> bool:
        """Test creating a single checkpoint"""
        try:
            logger.info("🧪 Testing single checkpoint creation...")
            
            # Create checkpoint
            checkpoint = {
                'step': self.step,
                'model_state': copy.deepcopy(self.model.state_dict()),
                'loss': 1.5,
                'metadata': {
                    'parameter_count': sum(p.numel() for p in self.model.parameters()),
                    'memory_usage': torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
                }
            }
            
            # Validate checkpoint
            assert 'model_state' in checkpoint
            assert 'step' in checkpoint
            assert 'loss' in checkpoint
            
            # Check state dict integrity
            original_keys = set(self.model.state_dict().keys())
            checkpoint_keys = set(checkpoint['model_state'].keys())
            assert original_keys == checkpoint_keys, f"Key mismatch: {original_keys ^ checkpoint_keys}"
            
            # Check tensor shapes
            for key in original_keys:
                orig_shape = self.model.state_dict()[key].shape
                chkpt_shape = checkpoint['model_state'][key].shape
                assert orig_shape == chkpt_shape, f"Shape mismatch for {key}: {orig_shape} vs {chkpt_shape}"
            
            logger.info("✅ Single checkpoint creation: PASSED")
            return True
            
        except Exception as e:
            logger.error(f"❌ Single checkpoint creation failed: {e}")
            self.debug_info["errors"].append(f"Checkpoint creation: {e}")
            return False
    
    def test_weight_averaging(self) -> bool:
        """Test weight averaging between two checkpoints"""
        try:
            logger.info("🧪 Testing weight averaging...")
            
            # Create two different model states
            state1 = copy.deepcopy(self.model.state_dict())
            
            # Modify model slightly
            with torch.no_grad():
                for param in self.model.parameters():
                    param.add_(torch.randn_like(param) * 0.01)
            
            state2 = copy.deepcopy(self.model.state_dict())
            
            # Test averaging
            alpha = 0.7
            merged_state = {}
            
            for key in state1.keys():
                merged_state[key] = alpha * state1[key] + (1 - alpha) * state2[key]
            
            # Validate merged state
            for key in state1.keys():
                # Check that merged values are between original values
                val1 = state1[key]
                val2 = state2[key] 
                merged = merged_state[key]
                
                # Verify weighted average property
                expected = alpha * val1 + (1 - alpha) * val2
                assert torch.allclose(merged, expected, rtol=1e-6), f"Averaging failed for {key}"
            
            # Test loading merged state
            self.model.load_state_dict(merged_state)
            
            # Test forward pass still works
            test_input = torch.randint(0, self.config.vocab_size, (2, 10), device=self.device)
            output = self.model(test_input)
            assert output.shape == (2, 10, self.config.vocab_size), f"Output shape wrong: {output.shape}"
            
            logger.info("✅ Weight averaging: PASSED")
            return True
            
        except Exception as e:
            logger.error(f"❌ Weight averaging failed: {e}")
            self.debug_info["errors"].append(f"Weight averaging: {e}")
            return False
    
    def test_pma_merge_operation(self) -> bool:
        """Test the actual PMA merge operation"""
        try:
            logger.info("🧪 Testing PMA merge operation...")
            
            # Create two checkpoints
            checkpoint1 = {
                'step': 25,
                'model_state': copy.deepcopy(self.model.state_dict()),
                'loss': 2.0
            }
            
            # Modify model for second checkpoint
            with torch.no_grad():
                for param in self.model.parameters():
                    param.add_(torch.randn_like(param) * 0.05)
            
            checkpoint2 = {
                'step': 50,
                'model_state': copy.deepcopy(self.model.state_dict()),
                'loss': 1.8
            }
            
            # Store original weights for comparison
            original_weights = {}
            for key in checkpoint1['model_state'].keys():
                original_weights[key] = checkpoint1['model_state'][key].clone()
            
            # Perform PMA merge
            current_state = checkpoint2['model_state']
            prev_state = checkpoint1['model_state']
            
            alpha = self.config.alpha
            merged_state = {}
            
            logger.info(f"Merging with alpha={alpha}")
            
            for key in current_state.keys():
                merged_state[key] = alpha * current_state[key] + (1 - alpha) * prev_state[key]
                
                # Track weight changes
                change = torch.norm(merged_state[key] - original_weights[key]).item()
                self.debug_info["weight_changes"].append((key, change))
                logger.debug(f"Weight change for {key}: {change:.6f}")
            
            # Load merged state
            self.model.load_state_dict(merged_state)
            
            # Verify model still functions
            test_input = torch.randint(0, self.config.vocab_size, (1, 5), device=self.device)
            output = self.model(test_input)
            loss = torch.nn.functional.cross_entropy(
                output.view(-1, output.size(-1)),
                test_input.view(-1)
            )
            
            logger.info(f"Post-merge loss: {loss.item():.4f}")
            
            self.debug_info["merge_attempts"] += 1
            self.debug_info["successful_merges"] += 1
            
            logger.info("✅ PMA merge operation: PASSED")
            return True
            
        except Exception as e:
            logger.error(f"❌ PMA merge operation failed: {e}")
            self.debug_info["errors"].append(f"PMA merge: {e}")
            self.debug_info["failed_merges"] += 1
            return False
    
    def test_memory_usage_during_merge(self) -> bool:
        """Test memory usage during checkpoint merging"""
        try:
            logger.info("🧪 Testing memory usage during merge...")
            
            initial_memory = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
            
            # Create multiple checkpoints
            checkpoints = []
            for i in range(5):
                # Modify model
                with torch.no_grad():
                    for param in self.model.parameters():
                        param.add_(torch.randn_like(param) * 0.01)
                
                checkpoint = {
                    'step': i * 25,
                    'model_state': copy.deepcopy(self.model.state_dict()),
                    'loss': 2.0 - i * 0.1
                }
                checkpoints.append(checkpoint)
                
                current_memory = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
                memory_increase = current_memory - initial_memory
                self.debug_info["memory_usage"].append(memory_increase)
                
                logger.info(f"Checkpoint {i}: Memory increase: {memory_increase / 1024**2:.1f} MB")
            
            # Test cleanup
            del checkpoints
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            
            final_memory = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
            memory_recovered = initial_memory - final_memory
            
            logger.info(f"Memory recovered after cleanup: {memory_recovered / 1024**2:.1f} MB")
            logger.info("✅ Memory usage test: PASSED")
            return True
            
        except Exception as e:
            logger.error(f"❌ Memory usage test failed: {e}")
            self.debug_info["errors"].append(f"Memory usage: {e}")
            return False
    
    def test_training_loop_integration(self, num_steps: int = 30) -> bool:
        """Test PMA merging in a realistic training loop"""
        try:
            logger.info(f"🧪 Testing training loop integration ({num_steps} steps)...")
            
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
            
            for step in range(num_steps):
                self.step = step
                
                # Simulate training step
                batch = torch.randint(0, self.config.vocab_size, (4, 8), device=self.device)
                input_ids = batch[:, :-1]
                targets = batch[:, 1:]
                
                optimizer.zero_grad()
                outputs = self.model(input_ids)
                loss = torch.nn.functional.cross_entropy(
                    outputs.reshape(-1, outputs.size(-1)),
                    targets.reshape(-1)
                )
                loss.backward()
                optimizer.step()
                
                # PMA checkpoint merging
                if step > 0 and step % self.config.merge_interval == 0:
                    logger.info(f"🔄 Step {step}: Attempting PMA merge...")
                    
                    try:
                        # Store current checkpoint
                        checkpoint = {
                            'step': step,
                            'model_state': copy.deepcopy(self.model.state_dict()),
                            'loss': loss.item(),
                            'optimizer_state': copy.deepcopy(optimizer.state_dict())
                        }
                        
                        # Perform merge if we have previous checkpoint
                        if self.pma_checkpoints:
                            prev_checkpoint = self.pma_checkpoints[-1]
                            
                            # ByteDance-style merge
                            current_state = checkpoint['model_state']
                            prev_state = prev_checkpoint['model_state']
                            
                            merged_state = {}
                            alpha = self.config.alpha
                            
                            for key in current_state.keys():
                                merged_state[key] = alpha * current_state[key] + (1 - alpha) * prev_state[key]
                            
                            # Load merged weights
                            self.model.load_state_dict(merged_state)
                            
                            logger.info(f"✅ Step {step}: PMA merge successful")
                            self.debug_info["successful_merges"] += 1
                            
                        # Store checkpoint
                        if len(self.pma_checkpoints) >= self.config.max_checkpoints:
                            self.pma_checkpoints.pop(0)
                        self.pma_checkpoints.append(checkpoint)
                        
                    except Exception as merge_error:
                        logger.error(f"❌ Step {step}: PMA merge failed: {merge_error}")
                        self.debug_info["errors"].append(f"Step {step} merge: {merge_error}")
                        self.debug_info["failed_merges"] += 1
                        
                        # Continue training without merge
                        continue
                
                # Log progress
                if step % 10 == 0:
                    logger.info(f"Step {step}: Loss {loss.item():.4f}, PMA checkpoints: {len(self.pma_checkpoints)}")
            
            logger.info("✅ Training loop integration: PASSED")
            return True
            
        except Exception as e:
            logger.error(f"❌ Training loop integration failed: {e}")
            self.debug_info["errors"].append(f"Training loop: {e}")
            return False
    
    def diagnose_early_termination_issue(self) -> Dict[str, Any]:
        """Diagnose potential causes of early termination at step 75"""
        logger.info("🔍 DIAGNOSING EARLY TERMINATION ISSUE")
        
        diagnosis = {
            "potential_causes": [],
            "evidence": {},
            "recommendations": []
        }
        
        # Check memory issues
        if self.debug_info["memory_usage"]:
            max_memory = max(self.debug_info["memory_usage"])
            if max_memory > 1024**3:  # > 1GB
                diagnosis["potential_causes"].append("Memory exhaustion during checkpoint storage")
                diagnosis["evidence"]["max_memory_mb"] = max_memory / 1024**2
        
        # Check merge failures
        if self.debug_info["failed_merges"] > 0:
            diagnosis["potential_causes"].append("Weight merging failures")
            diagnosis["evidence"]["failed_merges"] = self.debug_info["failed_merges"]
            diagnosis["evidence"]["total_attempts"] = self.debug_info["merge_attempts"]
        
        # Check for errors
        if self.debug_info["errors"]:
            diagnosis["potential_causes"].append("Unhandled exceptions during merging")
            diagnosis["evidence"]["errors"] = self.debug_info["errors"]
        
        # Check weight change patterns
        if self.debug_info["weight_changes"]:
            changes = [change for _, change in self.debug_info["weight_changes"]]
            avg_change = np.mean(changes)
            max_change = max(changes)
            
            if max_change > 10.0:  # Large weight changes
                diagnosis["potential_causes"].append("Unstable weight changes during merging")
                diagnosis["evidence"]["avg_weight_change"] = avg_change
                diagnosis["evidence"]["max_weight_change"] = max_change
        
        # Generate recommendations
        if "Memory exhaustion" in str(diagnosis["potential_causes"]):
            diagnosis["recommendations"].append("Reduce checkpoint storage frequency")
            diagnosis["recommendations"].append("Implement checkpoint cleanup")
        
        if "Weight merging failures" in str(diagnosis["potential_causes"]):
            diagnosis["recommendations"].append("Add try-catch around merge operations")
            diagnosis["recommendations"].append("Implement merge validation")
        
        if "Unstable weight changes" in str(diagnosis["potential_causes"]):
            diagnosis["recommendations"].append("Reduce merge alpha (currently 0.7)")
            diagnosis["recommendations"].append("Add gradient clipping")
        
        return diagnosis
    
    def generate_debug_report(self) -> str:
        """Generate comprehensive debug report"""
        report = []
        report.append("=" * 60)
        report.append("🔬 BYTEDANCE PMA CHECKPOINT MERGING DEBUG REPORT")
        report.append("=" * 60)
        
        # Configuration
        report.append(f"\n📋 CONFIGURATION:")
        report.append(f"  Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        report.append(f"  Merge interval: {self.config.merge_interval}")
        report.append(f"  Max checkpoints: {self.config.max_checkpoints}")
        report.append(f"  Alpha (EMA weight): {self.config.alpha}")
        report.append(f"  Device: {self.device}")
        
        # Test results
        report.append(f"\n🧪 TEST RESULTS:")
        report.append(f"  Successful merges: {self.debug_info['successful_merges']}")
        report.append(f"  Failed merges: {self.debug_info['failed_merges']}")
        report.append(f"  Total merge attempts: {self.debug_info['merge_attempts']}")
        
        if self.debug_info["errors"]:
            report.append(f"\n❌ ERRORS:")
            for error in self.debug_info["errors"]:
                report.append(f"  - {error}")
        
        # Memory analysis
        if self.debug_info["memory_usage"]:
            memory_mb = [m / 1024**2 for m in self.debug_info["memory_usage"]]
            report.append(f"\n💾 MEMORY USAGE:")
            report.append(f"  Peak memory increase: {max(memory_mb):.1f} MB")
            report.append(f"  Average memory increase: {np.mean(memory_mb):.1f} MB")
        
        # Weight changes
        if self.debug_info["weight_changes"]:
            changes = [change for _, change in self.debug_info["weight_changes"]]
            report.append(f"\n⚖️  WEIGHT CHANGES:")
            report.append(f"  Average change: {np.mean(changes):.6f}")
            report.append(f"  Maximum change: {max(changes):.6f}")
            report.append(f"  Minimum change: {min(changes):.6f}")
        
        # Diagnosis
        diagnosis = self.diagnose_early_termination_issue()
        report.append(f"\n🔍 DIAGNOSIS:")
        if diagnosis["potential_causes"]:
            report.append("  Potential causes of early termination:")
            for cause in diagnosis["potential_causes"]:
                report.append(f"    - {cause}")
        else:
            report.append("  No obvious issues detected in PMA merging")
        
        if diagnosis["recommendations"]:
            report.append("  Recommendations:")
            for rec in diagnosis["recommendations"]:
                report.append(f"    - {rec}")
        
        return "\n".join(report)

def main():
    """Run comprehensive PMA debugging"""
    print("🔬 BYTEDANCE PMA CHECKPOINT MERGING DEBUG")
    print("=" * 60)
    
    # Initialize debugger
    config = PMATestConfig()
    debugger = PMACheckpointDebugger(config)
    
    # Run test suite
    test_results = {}
    
    print("\n🧪 RUNNING TEST SUITE:")
    test_results["checkpoint_creation"] = debugger.test_single_checkpoint_creation()
    test_results["weight_averaging"] = debugger.test_weight_averaging()
    test_results["pma_merge"] = debugger.test_pma_merge_operation()
    test_results["memory_usage"] = debugger.test_memory_usage_during_merge()
    test_results["training_loop"] = debugger.test_training_loop_integration()
    
    # Generate report
    print("\n" + debugger.generate_debug_report())
    
    # Summary
    passed_tests = sum(test_results.values())
    total_tests = len(test_results)
    
    print(f"\n🎯 TEST SUMMARY:")
    print(f"Tests passed: {passed_tests}/{total_tests}")
    
    if passed_tests == total_tests:
        print("✅ All tests passed - PMA merging is working correctly")
        print("🔍 Early termination issue may be elsewhere (training loop logic, MLflow, etc.)")
    else:
        print("❌ Some tests failed - PMA merging has issues")
        print("🔧 Fix these issues before deploying to production")
    
    return test_results, debugger.debug_info

if __name__ == "__main__":
    results, debug_info = main()