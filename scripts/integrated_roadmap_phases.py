#!/usr/bin/env python3
"""
Integrated Roadmap Phases - Complete Implementation
Combines all Phase 1-3 components into a unified system

Components Integrated:
- Phase 1: Adaptive Training + Mercury Prototype + ByteDance PMA
- Phase 2: LLaDA Masked Diffusion + Coarse-to-Fine Generation
- Phase 3: TTRL Test-Time Learning + Titans Memory

Expected Performance:
- 100+ tokens/sec generation speed
- <15 perplexity (75% reduction target)
- 2M+ token context handling
- 211% improvement via test-time learning
"""

import os
import sys
import time
import logging
import asyncio
import threading
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import mlflow

# Import our phase implementations
sys.path.append(str(Path(__file__).parent))
from adaptive_training import AdaptiveTrainer, AdaptiveTrainingConfig
from mercury_prototype import MercuryPrototype, MercuryConfig
from ttrl_implementation import TTRLTrainer, TTRLConfig
from titans_memory import TitansTrainer, TitansMemoryConfig
from llada_masked_diffusion import LLaDATrainer, LLaDAConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class IntegratedRoadmapConfig:
    """Configuration for integrated roadmap execution"""
    
    # Phase execution control
    execute_phase1: bool = True
    execute_phase2: bool = True
    execute_phase3: bool = True
    
    # Performance targets
    target_perplexity: float = 15.0      # <15 target (75% reduction from ~60)
    target_generation_speed: float = 100.0  # 100+ tokens/sec
    target_context_length: int = 2_000_000   # 2M tokens
    target_ttrl_improvement: float = 2.11    # 211% improvement
    
    # Training parameters
    phase1_steps: int = 1000
    phase2_steps: int = 1000  
    phase3_steps: int = 500
    
    # Integration settings
    share_model_weights: bool = True      # Share weights between phases
    progressive_training: bool = True     # Train phases sequentially
    parallel_evaluation: bool = True      # Evaluate phases in parallel
    
    # Resource management
    use_gpu_if_available: bool = True
    max_memory_usage: float = 0.8        # 80% of available memory
    checkpoint_frequency: int = 200
    
    # MLflow configuration
    mlflow_tracking_uri: str = "http://<gpu-host>:30500"
    mlflow_experiment: str = "integrated-roadmap-phases"


class IntegratedRoadmapOrchestrator:
    """Orchestrator for integrated roadmap execution"""
    
    def __init__(self, config: IntegratedRoadmapConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() and config.use_gpu_if_available else "cpu")
        
        # Phase components
        self.phase1_trainer = None
        self.phase2_trainer = None  
        self.phase3_trainer = None
        self.mercury_prototype = None
        
        # Shared model state
        self.shared_model_state = None
        self.integration_results = {}
        
        # Performance tracking
        self.phase_results = {
            "phase1": {},
            "phase2": {},
            "phase3": {},
            "integrated": {}
        }
        
        # Setup MLflow
        self.setup_mlflow()
        
        logger.info("🚀 Integrated Roadmap Orchestrator initialized")
        logger.info(f"Device: {self.device}")
        logger.info(f"Phases to execute: {self._get_enabled_phases()}")
    
    def _get_enabled_phases(self) -> List[str]:
        """Get list of enabled phases"""
        phases = []
        if self.config.execute_phase1:
            phases.append("Phase 1")
        if self.config.execute_phase2:
            phases.append("Phase 2")
        if self.config.execute_phase3:
            phases.append("Phase 3")
        return phases
    
    def setup_mlflow(self):
        """Setup integrated MLflow tracking"""
        try:
            mlflow.set_tracking_uri(self.config.mlflow_tracking_uri)
            mlflow.set_experiment(self.config.mlflow_experiment)
            mlflow.start_run(run_name=f"integrated-roadmap-{int(time.time())}")
            
            # Log integrated configuration
            mlflow.log_params({
                "orchestrator_type": "IntegratedRoadmap",
                "phases_enabled": ",".join(self._get_enabled_phases()),
                "target_perplexity": self.config.target_perplexity,
                "target_generation_speed": self.config.target_generation_speed,
                "target_context_length": self.config.target_context_length,
                "target_ttrl_improvement": self.config.target_ttrl_improvement,
                "share_model_weights": self.config.share_model_weights,
                "progressive_training": self.config.progressive_training,
                "device": str(self.device)
            })
            
            logger.info("✅ Integrated MLflow tracking initialized")
            
        except Exception as e:
            logger.warning(f"MLflow setup failed: {e}")
    
    def initialize_phase1(self) -> AdaptiveTrainer:
        """Initialize Phase 1: Adaptive Training + Mercury"""
        logger.info("🔧 Initializing Phase 1: Adaptive Training + Mercury")
        
        # Adaptive training configuration
        adaptive_config = AdaptiveTrainingConfig(
            total_steps=self.config.phase1_steps,
            mlflow_experiment=f"{self.config.mlflow_experiment}-phase1",
            target_perplexity=self.config.target_perplexity
        )
        
        # Mercury configuration
        mercury_config = MercuryConfig(
            target_tokens_per_sec=int(self.config.target_generation_speed),
            mlflow_experiment=f"{self.config.mlflow_experiment}-mercury"
        )
        
        # Initialize trainers
        self.phase1_trainer = AdaptiveTrainer(adaptive_config)
        self.mercury_prototype = MercuryPrototype(mercury_config)
        
        logger.info("✅ Phase 1 components initialized")
        return self.phase1_trainer
    
    def initialize_phase2(self) -> LLaDATrainer:
        """Initialize Phase 2: LLaDA Masked Diffusion"""
        logger.info("🔧 Initializing Phase 2: LLaDA Masked Diffusion")
        
        llada_config = LLaDAConfig(
            target_perplexity=self.config.target_perplexity,
            mlflow_experiment=f"{self.config.mlflow_experiment}-phase2"
        )
        
        self.phase2_trainer = LLaDATrainer(llada_config)
        
        # Share weights from Phase 1 if enabled
        if self.config.share_model_weights and self.shared_model_state is not None:
            logger.info("🔄 Sharing model weights from Phase 1 to Phase 2")
            try:
                # Load compatible weights
                compatible_state = self._extract_compatible_weights(
                    self.shared_model_state, 
                    self.phase2_trainer.model
                )
                self.phase2_trainer.model.load_state_dict(compatible_state, strict=False)
                logger.info("✅ Weights shared successfully")
            except Exception as e:
                logger.warning(f"Weight sharing failed: {e}")
        
        logger.info("✅ Phase 2 initialized")
        return self.phase2_trainer
    
    def initialize_phase3(self) -> Tuple[TTRLTrainer, TitansTrainer]:
        """Initialize Phase 3: TTRL + Titans Memory"""
        logger.info("🔧 Initializing Phase 3: TTRL + Titans Memory")
        
        # TTRL configuration
        ttrl_config = TTRLConfig(
            max_test_steps=self.config.phase3_steps,
            target_improvement=self.config.target_ttrl_improvement,
            mlflow_experiment=f"{self.config.mlflow_experiment}-ttrl"
        )
        
        # Titans configuration  
        titans_config = TitansMemoryConfig(
            target_context_length=self.config.target_context_length,
            mlflow_experiment=f"{self.config.mlflow_experiment}-titans"
        )
        
        # Initialize trainers
        ttrl_trainer = TTRLTrainer(ttrl_config)
        titans_trainer = TitansTrainer(titans_config)
        
        # Share weights if enabled
        if self.config.share_model_weights and self.shared_model_state is not None:
            logger.info("🔄 Sharing model weights to Phase 3 components")
            try:
                # Share to TTRL
                ttrl_compatible = self._extract_compatible_weights(
                    self.shared_model_state, ttrl_trainer.model
                )
                ttrl_trainer.model.load_state_dict(ttrl_compatible, strict=False)
                
                # Share to Titans
                titans_compatible = self._extract_compatible_weights(
                    self.shared_model_state, titans_trainer.model
                )
                titans_trainer.model.load_state_dict(titans_compatible, strict=False)
                
                logger.info("✅ Weights shared to Phase 3 components")
            except Exception as e:
                logger.warning(f"Phase 3 weight sharing failed: {e}")
        
        logger.info("✅ Phase 3 initialized")
        return ttrl_trainer, titans_trainer
    
    def _extract_compatible_weights(self, source_state: Dict[str, torch.Tensor], 
                                  target_model: nn.Module) -> Dict[str, torch.Tensor]:
        """Extract compatible weights between models"""
        target_state = target_model.state_dict()
        compatible_state = {}
        
        for name, param in source_state.items():
            if name in target_state and param.shape == target_state[name].shape:
                compatible_state[name] = param
        
        logger.info(f"Extracted {len(compatible_state)}/{len(target_state)} compatible weights")
        return compatible_state
    
    def execute_phase1(self) -> Dict[str, Any]:
        """Execute Phase 1: Adaptive Training + Mercury"""
        logger.info("=" * 60)
        logger.info("🚀 EXECUTING PHASE 1: Adaptive Training + Mercury")
        logger.info("=" * 60)
        
        phase1_trainer = self.initialize_phase1()
        start_time = time.time()
        
        # Run adaptive training
        logger.info("📚 Running adaptive training...")
        adaptive_results = phase1_trainer.train()
        
        # Save model state for sharing
        if self.config.share_model_weights:
            self.shared_model_state = phase1_trainer.model.state_dict().copy()
        
        # Run Mercury prototype evaluation
        logger.info("⚡ Running Mercury prototype evaluation...")
        mercury_results = self.mercury_prototype.run_prototype()
        
        phase1_time = time.time() - start_time
        
        # Combine results
        phase1_results = {
            "adaptive_training": adaptive_results,
            "mercury_prototype": mercury_results,
            "phase_time": phase1_time,
            "perplexity_achieved": adaptive_results.get("eval_perplexity", float('inf')),
            "generation_speed": mercury_results.get("generation_speed_tokens_per_sec", 0),
            "perplexity_target_met": adaptive_results.get("eval_perplexity", float('inf')) <= self.config.target_perplexity,
            "speed_target_met": mercury_results.get("generation_speed_tokens_per_sec", 0) >= self.config.target_generation_speed
        }
        
        # Log phase results
        try:
            mlflow.log_metrics({
                "phase1_perplexity": phase1_results["perplexity_achieved"],
                "phase1_generation_speed": phase1_results["generation_speed"],
                "phase1_time_seconds": phase1_time,
                "phase1_perplexity_target_met": phase1_results["perplexity_target_met"],
                "phase1_speed_target_met": phase1_results["speed_target_met"]
            })
        except Exception as e:
            logger.warning(f"Phase 1 MLflow logging failed: {e}")
        
        self.phase_results["phase1"] = phase1_results
        
        logger.info("✅ Phase 1 completed")
        logger.info(f"   Perplexity: {phase1_results['perplexity_achieved']:.2f} (Target: {self.config.target_perplexity})")
        logger.info(f"   Speed: {phase1_results['generation_speed']:.1f} tok/s (Target: {self.config.target_generation_speed})")
        
        return phase1_results
    
    def execute_phase2(self) -> Dict[str, Any]:
        """Execute Phase 2: LLaDA Masked Diffusion"""
        logger.info("=" * 60)
        logger.info("🚀 EXECUTING PHASE 2: LLaDA Masked Diffusion")
        logger.info("=" * 60)
        
        phase2_trainer = self.initialize_phase2()
        start_time = time.time()
        
        # Run LLaDA training
        logger.info("🎭 Running LLaDA masked diffusion training...")
        llada_results = phase2_trainer.train(num_steps=self.config.phase2_steps)
        
        phase2_time = time.time() - start_time
        
        # Extract key metrics
        phase2_results = {
            "llada_training": llada_results,
            "phase_time": phase2_time,
            "bidirectional_accuracy": llada_results.get("avg_bidirectional_accuracy", 0),
            "reversal_curse_broken": llada_results.get("target_achieved", False)
        }
        
        # Update shared model state
        if self.config.share_model_weights:
            # Merge the learned capabilities
            current_state = phase2_trainer.model.state_dict().copy()
            self.shared_model_state.update(current_state)
        
        # Log phase results
        try:
            mlflow.log_metrics({
                "phase2_bidirectional_accuracy": phase2_results["bidirectional_accuracy"],
                "phase2_time_seconds": phase2_time,
                "phase2_reversal_curse_broken": phase2_results["reversal_curse_broken"]
            })
        except Exception as e:
            logger.warning(f"Phase 2 MLflow logging failed: {e}")
        
        self.phase_results["phase2"] = phase2_results
        
        logger.info("✅ Phase 2 completed")
        logger.info(f"   Bidirectional Accuracy: {phase2_results['bidirectional_accuracy']:.3f}")
        logger.info(f"   Reversal Curse Broken: {phase2_results['reversal_curse_broken']}")
        
        return phase2_results
    
    def execute_phase3(self) -> Dict[str, Any]:
        """Execute Phase 3: TTRL + Titans Memory"""
        logger.info("=" * 60)
        logger.info("🚀 EXECUTING PHASE 3: TTRL + Titans Memory")
        logger.info("=" * 60)
        
        ttrl_trainer, titans_trainer = self.initialize_phase3()
        start_time = time.time()
        
        if self.config.parallel_evaluation:
            # Run TTRL and Titans in parallel
            logger.info("🔄 Running TTRL and Titans in parallel...")
            
            def run_ttrl():
                return ttrl_trainer.run_test_time_learning()
            
            def run_titans():
                return titans_trainer.train(num_steps=self.config.phase3_steps)
            
            # Use threading for parallel execution
            ttrl_thread = threading.Thread(target=lambda: setattr(run_ttrl, 'result', run_ttrl()))
            titans_thread = threading.Thread(target=lambda: setattr(run_titans, 'result', run_titans()))
            
            ttrl_thread.start()
            titans_thread.start()
            
            ttrl_thread.join()
            titans_thread.join()
            
            ttrl_results = getattr(run_ttrl, 'result', {})
            titans_results = getattr(run_titans, 'result', {})
        else:
            # Sequential execution
            logger.info("🧠 Running TTRL test-time learning...")
            ttrl_results = ttrl_trainer.run_test_time_learning()
            
            logger.info("💾 Running Titans memory training...")
            titans_results = titans_trainer.train(num_steps=self.config.phase3_steps)
        
        phase3_time = time.time() - start_time
        
        # Extract key metrics
        phase3_results = {
            "ttrl_results": ttrl_results,
            "titans_results": titans_results,
            "phase_time": phase3_time,
            "ttrl_improvement": ttrl_results.get("improvement_percent", 0),
            "ttrl_target_met": ttrl_results.get("target_achieved", False),
            "titans_context_capability": max([result.get("accuracy", 0) for result in titans_results.values()]) if titans_results else 0
        }
        
        # Log phase results
        try:
            mlflow.log_metrics({
                "phase3_ttrl_improvement": phase3_results["ttrl_improvement"],
                "phase3_ttrl_target_met": phase3_results["ttrl_target_met"],
                "phase3_titans_context_accuracy": phase3_results["titans_context_capability"],
                "phase3_time_seconds": phase3_time
            })
        except Exception as e:
            logger.warning(f"Phase 3 MLflow logging failed: {e}")
        
        self.phase_results["phase3"] = phase3_results
        
        logger.info("✅ Phase 3 completed")
        logger.info(f"   TTRL Improvement: {phase3_results['ttrl_improvement']:.1f}% (Target: 211%)")
        logger.info(f"   Titans Context Accuracy: {phase3_results['titans_context_capability']:.3f}")
        
        return phase3_results
    
    def evaluate_integrated_performance(self) -> Dict[str, Any]:
        """Evaluate overall integrated system performance"""
        logger.info("📊 Evaluating integrated system performance...")
        
        # Collect all metrics
        integrated_metrics = {
            "total_phases_executed": len([p for p in [self.config.execute_phase1, 
                                                    self.config.execute_phase2, 
                                                    self.config.execute_phase3] if p]),
            "total_execution_time": sum([
                self.phase_results.get("phase1", {}).get("phase_time", 0),
                self.phase_results.get("phase2", {}).get("phase_time", 0), 
                self.phase_results.get("phase3", {}).get("phase_time", 0)
            ])
        }
        
        # Performance targets achievement
        targets_met = {
            "perplexity_target": False,
            "speed_target": False,
            "context_target": False,
            "ttrl_target": False
        }
        
        # Check Phase 1 targets
        if "phase1" in self.phase_results:
            p1 = self.phase_results["phase1"]
            targets_met["perplexity_target"] = p1.get("perplexity_target_met", False)
            targets_met["speed_target"] = p1.get("speed_target_met", False)
            integrated_metrics["final_perplexity"] = p1.get("perplexity_achieved", float('inf'))
            integrated_metrics["final_generation_speed"] = p1.get("generation_speed", 0)
        
        # Check Phase 3 targets
        if "phase3" in self.phase_results:
            p3 = self.phase_results["phase3"]
            targets_met["ttrl_target"] = p3.get("ttrl_target_met", False)
            targets_met["context_target"] = p3.get("titans_context_capability", 0) >= 0.8
            integrated_metrics["ttrl_improvement"] = p3.get("ttrl_improvement", 0)
            integrated_metrics["context_capability"] = p3.get("titans_context_capability", 0)
        
        # Overall success rate
        total_targets = len(targets_met)
        targets_achieved = sum(targets_met.values())
        integrated_metrics["overall_success_rate"] = targets_achieved / total_targets if total_targets > 0 else 0
        integrated_metrics["targets_met"] = targets_met
        
        self.phase_results["integrated"] = integrated_metrics
        
        return integrated_metrics
    
    def run_integrated_roadmap(self) -> Dict[str, Any]:
        """Run complete integrated roadmap execution"""
        logger.info("🚀 STARTING INTEGRATED ROADMAP EXECUTION")
        logger.info("=" * 80)
        
        total_start_time = time.time()
        
        # Execute phases based on configuration
        if self.config.execute_phase1:
            self.execute_phase1()
        
        if self.config.execute_phase2:
            self.execute_phase2()
        
        if self.config.execute_phase3:
            self.execute_phase3()
        
        # Final integrated evaluation
        integrated_results = self.evaluate_integrated_performance()
        total_time = time.time() - total_start_time
        
        # Final summary
        logger.info("=" * 80)
        logger.info("🎉 INTEGRATED ROADMAP EXECUTION COMPLETED!")
        logger.info("=" * 80)
        logger.info(f"Total execution time: {total_time:.1f}s")
        logger.info(f"Overall success rate: {integrated_results['overall_success_rate']*100:.1f}%")
        
        if "phase1" in self.phase_results:
            p1 = self.phase_results["phase1"]
            status1 = "✅" if p1.get("perplexity_target_met") and p1.get("speed_target_met") else "❌"
            logger.info(f"Phase 1: Perplexity {p1.get('perplexity_achieved', 'N/A'):.2f}, Speed {p1.get('generation_speed', 'N/A'):.1f} tok/s {status1}")
        
        if "phase2" in self.phase_results:
            p2 = self.phase_results["phase2"]
            status2 = "✅" if p2.get("reversal_curse_broken") else "❌"
            logger.info(f"Phase 2: Bidirectional Accuracy {p2.get('bidirectional_accuracy', 'N/A'):.3f} {status2}")
        
        if "phase3" in self.phase_results:
            p3 = self.phase_results["phase3"]
            status3 = "✅" if p3.get("ttrl_target_met") else "❌"
            logger.info(f"Phase 3: TTRL {p3.get('ttrl_improvement', 'N/A'):.1f}%, Context Acc {p3.get('titans_context_capability', 'N/A'):.3f} {status3}")
        
        # Log final integrated results
        try:
            mlflow.log_metrics({
                "total_execution_time": total_time,
                "overall_success_rate": integrated_results["overall_success_rate"],
                "phases_executed": integrated_results["total_phases_executed"]
            })
            
            # Log target achievements
            for target_name, achieved in integrated_results["targets_met"].items():
                mlflow.log_metric(f"target_{target_name}_achieved", achieved)
            
            mlflow.end_run()
            logger.info("✅ Final MLflow results saved")
        except Exception as e:
            logger.warning(f"Final MLflow logging failed: {e}")
        
        return {
            "phase_results": self.phase_results,
            "integrated_results": integrated_results,
            "total_time": total_time
        }


def main():
    """Main execution function"""
    
    # Configuration
    config = IntegratedRoadmapConfig(
        execute_phase1=True,
        execute_phase2=True,
        execute_phase3=True,
        phase1_steps=500,  # Shorter for demo
        phase2_steps=500,
        phase3_steps=250,
        progressive_training=True,
        share_model_weights=True,
        parallel_evaluation=True
    )
    
    # Create orchestrator and run integrated roadmap
    orchestrator = IntegratedRoadmapOrchestrator(config)
    results = orchestrator.run_integrated_roadmap()
    
    # Summary
    print(f"\n🎯 Integrated Roadmap Results:")
    print(f"Total Time: {results['total_time']:.1f}s")
    print(f"Success Rate: {results['integrated_results']['overall_success_rate']*100:.1f}%")
    
    for target, achieved in results['integrated_results']['targets_met'].items():
        status = "✅" if achieved else "❌"
        print(f"{target}: {status}")
    
    return results


if __name__ == "__main__":
    results = main()