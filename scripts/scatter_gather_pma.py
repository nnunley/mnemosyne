#!/usr/bin/env python3
"""
Scatter/Gather PMA (Pre-trained Model Averaging) Implementation
Based on ByteDance paper but with proper distributed architecture

Key improvements over sequential approach:
1. True parallel training - no sequential dependencies
2. Fault tolerance - failed workers don't kill the job
3. Better resource utilization - all GPUs busy simultaneously
4. Easier debugging - each training unit is independent
5. Matches original ByteDance intent of parallel model averaging

Architecture:
- Scatter: Distribute independent 25-step training jobs to workers
- Gather: Collect all checkpoints and perform weighted averaging
- Iterate: Use merged checkpoint as base for next generation
"""

import ray
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging
import time
import copy
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import mlflow
import mlflow.pytorch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ScatterGatherConfig:
    """Configuration for scatter/gather PMA training"""
    # Model architecture
    vocab_size: int = 50257
    hidden_size: int = 384
    num_layers: int = 6
    num_heads: int = 6
    
    # Training parameters
    batch_size: int = 4
    sequence_length: int = 128
    steps_per_checkpoint: int = 25  # ByteDance interval
    num_generations: int = 12       # 300 total steps / 25 = 12
    learning_rate: float = 3e-4
    
    # Scatter/gather parameters
    num_workers: int = 4            # Number of parallel trainers
    merge_alpha: float = 0.7        # EMA weight for merging
    fault_tolerance: bool = True    # Continue if workers fail
    min_workers_for_merge: int = 2  # Minimum workers needed to merge
    
    # MLflow
    mlflow_uri: str = "http://<gpu-host>:30500"
    experiment_name: str = "scatter-gather-pma"
    
    # Ray resources
    gpu_per_worker: float = 0.25    # For testing on single GPU
    cpu_per_worker: int = 2


@ray.remote
class IndependentTrainer:
    """Ray actor for independent training units"""
    
    def __init__(self, worker_id: int, config: ScatterGatherConfig):
        self.worker_id = worker_id
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Each worker gets a unique random seed for initialization diversity
        torch.manual_seed(42 + worker_id * 1000)
        np.random.seed(42 + worker_id * 1000)
        
        logger.info(f"Worker {worker_id} initialized on {self.device}")
    
    def train_checkpoint_unit(
        self, 
        base_weights: Optional[Dict[str, torch.Tensor]], 
        generation: int,
        data_seed: int
    ) -> Dict[str, Any]:
        """Train for exactly one checkpoint interval (25 steps)"""
        
        start_time = time.time()
        
        try:
            # Create model
            from focused_roadmap_implementation import FocusedModel, RealisticTokenizer
            model = FocusedModel(self.config).to(self.device)
            
            # Load base weights if provided (after first generation)
            if base_weights is not None:
                model.load_state_dict(base_weights)
                logger.info(f"Worker {self.worker_id}: Loaded base weights for generation {generation}")
            else:
                # Add small random perturbation for diversity
                with torch.no_grad():
                    for param in model.parameters():
                        param.add_(torch.randn_like(param) * 0.01)
            
            # Setup optimizer
            optimizer = optim.AdamW(
                model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=0.01,
                betas=(0.9, 0.95)
            )
            
            # Create tokenizer with worker-specific seed for data diversity
            tokenizer = RealisticTokenizer(self.config.vocab_size)
            torch.manual_seed(data_seed + self.worker_id)
            
            # Training loop for exactly steps_per_checkpoint steps
            losses = []
            perplexities = []
            
            for step in range(self.config.steps_per_checkpoint):
                # Generate training batch with worker-specific data
                batch = tokenizer.create_realistic_batch(
                    self.config.batch_size,
                    self.config.sequence_length
                ).to(self.device)
                
                input_ids = batch[:, :-1]
                targets = batch[:, 1:]
                
                # Forward pass
                model.train()
                optimizer.zero_grad()
                
                logits, _ = model(input_ids)
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1)
                )
                
                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                # Track metrics
                losses.append(loss.item())
                perplexities.append(torch.exp(loss).item())
                
                if step % 5 == 0:
                    logger.info(
                        f"Worker {self.worker_id}, Gen {generation}, Step {step}: "
                        f"Loss {loss.item():.4f}, PPL {perplexities[-1]:.2f}"
                    )
            
            # Prepare checkpoint
            checkpoint = {
                'worker_id': self.worker_id,
                'generation': generation,
                'model_state': copy.deepcopy(model.state_dict()),
                'metrics': {
                    'avg_loss': np.mean(losses),
                    'final_loss': losses[-1],
                    'avg_perplexity': np.mean(perplexities),
                    'final_perplexity': perplexities[-1],
                },
                'training_time': time.time() - start_time,
                'success': True
            }
            
            logger.info(
                f"Worker {self.worker_id} completed generation {generation}: "
                f"Avg PPL {checkpoint['metrics']['avg_perplexity']:.2f}, "
                f"Time {checkpoint['training_time']:.1f}s"
            )
            
            return checkpoint
            
        except Exception as e:
            logger.error(f"Worker {self.worker_id} failed: {str(e)}")
            return {
                'worker_id': self.worker_id,
                'generation': generation,
                'model_state': None,
                'metrics': {},
                'error': str(e),
                'success': False
            }


@ray.remote
class PMAMerger:
    """Ray actor for checkpoint merging"""
    
    def __init__(self, config: ScatterGatherConfig):
        self.config = config
        logger.info("PMA Merger initialized")
    
    def merge_checkpoints(
        self, 
        checkpoints: List[Dict[str, Any]], 
        generation: int
    ) -> Tuple[Optional[Dict[str, torch.Tensor]], Dict[str, Any]]:
        """Merge multiple checkpoints using EMA strategy"""
        
        # Filter successful checkpoints
        valid_checkpoints = [cp for cp in checkpoints if cp['success'] and cp['model_state'] is not None]
        
        logger.info(
            f"Generation {generation}: Merging {len(valid_checkpoints)}/{len(checkpoints)} "
            f"successful checkpoints"
        )
        
        if len(valid_checkpoints) < self.config.min_workers_for_merge:
            logger.error(
                f"Not enough valid checkpoints ({len(valid_checkpoints)} < "
                f"{self.config.min_workers_for_merge})"
            )
            return None, {'error': 'Insufficient valid checkpoints'}
        
        # Sort by performance (lower perplexity is better)
        valid_checkpoints.sort(key=lambda cp: cp['metrics']['final_perplexity'])
        
        # Use best checkpoint as base
        merged_state = copy.deepcopy(valid_checkpoints[0]['model_state'])
        
        # Weighted averaging with other checkpoints
        alpha = self.config.merge_alpha
        for i, checkpoint in enumerate(valid_checkpoints[1:]):
            weight = (1 - alpha) / len(valid_checkpoints[1:])  # Equal weight for others
            
            for key in merged_state.keys():
                merged_state[key] = (
                    alpha * merged_state[key] + 
                    weight * checkpoint['model_state'][key]
                )
        
        # Compute merge statistics
        merge_stats = {
            'generation': generation,
            'num_checkpoints_merged': len(valid_checkpoints),
            'best_perplexity': valid_checkpoints[0]['metrics']['final_perplexity'],
            'avg_perplexity': np.mean([cp['metrics']['final_perplexity'] for cp in valid_checkpoints]),
            'worker_ids': [cp['worker_id'] for cp in valid_checkpoints],
            'merge_method': 'weighted_ema',
            'alpha': alpha
        }
        
        logger.info(
            f"Merge complete: Best PPL {merge_stats['best_perplexity']:.2f}, "
            f"Avg PPL {merge_stats['avg_perplexity']:.2f}"
        )
        
        return merged_state, merge_stats


class ScatterGatherOrchestrator:
    """Main orchestrator for scatter/gather PMA training"""
    
    def __init__(self, config: ScatterGatherConfig):
        self.config = config
        
        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init(address='auto')
        
        # Create Ray actors
        self.trainers = [
            IndependentTrainer.remote(worker_id=i, config=config)
            for i in range(config.num_workers)
        ]
        self.merger = PMAMerger.remote(config=config)
        
        # Setup MLflow
        self.setup_mlflow()
        
        logger.info(f"ScatterGather orchestrator initialized with {config.num_workers} workers")
    
    def setup_mlflow(self):
        """Setup MLflow tracking"""
        try:
            mlflow.set_tracking_uri(self.config.mlflow_uri)
            mlflow.set_experiment(self.config.experiment_name)
            self.run = mlflow.start_run(run_name=f"scatter-gather-{int(time.time())}")
            
            # Log configuration
            mlflow.log_params({
                "architecture": "scatter-gather-pma",
                "num_workers": self.config.num_workers,
                "steps_per_checkpoint": self.config.steps_per_checkpoint,
                "num_generations": self.config.num_generations,
                "total_steps": self.config.steps_per_checkpoint * self.config.num_generations,
                "merge_alpha": self.config.merge_alpha,
                "fault_tolerance": self.config.fault_tolerance,
                "min_workers_for_merge": self.config.min_workers_for_merge
            })
            
            logger.info("MLflow tracking initialized")
        except Exception as e:
            logger.warning(f"MLflow setup failed: {e}")
            self.run = None
    
    def train(self) -> Dict[str, Any]:
        """Run the complete scatter/gather training"""
        
        logger.info("=" * 60)
        logger.info("🚀 STARTING SCATTER/GATHER PMA TRAINING")
        logger.info("=" * 60)
        
        start_time = time.time()
        base_weights = None
        generation_stats = []
        
        for generation in range(self.config.num_generations):
            gen_start_time = time.time()
            logger.info(f"\n📊 Generation {generation + 1}/{self.config.num_generations}")
            
            # Scatter: Launch parallel training jobs
            training_futures = []
            data_seed = generation * 10000  # Different data for each generation
            
            for i, trainer in enumerate(self.trainers):
                future = trainer.train_checkpoint_unit.remote(
                    base_weights=base_weights,
                    generation=generation,
                    data_seed=data_seed
                )
                training_futures.append(future)
            
            logger.info(f"⚡ Launched {len(training_futures)} parallel training jobs")
            
            # Wait for results with timeout
            timeout = self.config.steps_per_checkpoint * 10  # 10s per step max
            ready_futures, remaining_futures = ray.wait(
                training_futures, 
                num_returns=len(training_futures),
                timeout=timeout
            )
            
            # Gather: Collect completed checkpoints
            checkpoints = ray.get(ready_futures)
            
            if remaining_futures:
                logger.warning(
                    f"⚠️  {len(remaining_futures)} workers timed out or failed"
                )
                if not self.config.fault_tolerance:
                    raise RuntimeError("Workers failed and fault tolerance is disabled")
            
            # Merge checkpoints
            merged_weights, merge_stats = ray.get(
                self.merger.merge_checkpoints.remote(checkpoints, generation)
            )
            
            if merged_weights is None:
                logger.error("❌ Merge failed - insufficient valid checkpoints")
                if not self.config.fault_tolerance:
                    raise RuntimeError("Merge failed")
                else:
                    logger.warning("Continuing with previous weights due to fault tolerance")
            else:
                base_weights = merged_weights
            
            # Track generation statistics
            gen_time = time.time() - gen_start_time
            gen_stats = {
                'generation': generation,
                'duration': gen_time,
                'checkpoints_completed': len(checkpoints),
                'checkpoints_merged': merge_stats.get('num_checkpoints_merged', 0),
                'best_perplexity': merge_stats.get('best_perplexity', float('inf')),
                'avg_perplexity': merge_stats.get('avg_perplexity', float('inf'))
            }
            generation_stats.append(gen_stats)
            
            # Log to MLflow
            if self.run:
                step = (generation + 1) * self.config.steps_per_checkpoint
                mlflow.log_metrics({
                    'generation': generation,
                    'checkpoints_completed': gen_stats['checkpoints_completed'],
                    'checkpoints_merged': gen_stats['checkpoints_merged'],
                    'best_perplexity': gen_stats['best_perplexity'],
                    'avg_perplexity': gen_stats['avg_perplexity'],
                    'generation_time': gen_time
                }, step=step)
            
            logger.info(
                f"✅ Generation {generation} complete in {gen_time:.1f}s: "
                f"Best PPL {gen_stats['best_perplexity']:.2f}"
            )
        
        # Training complete
        total_time = time.time() - start_time
        
        # Final evaluation
        final_stats = {
            'total_time': total_time,
            'total_generations': len(generation_stats),
            'total_steps': sum(g['checkpoints_merged'] * self.config.steps_per_checkpoint 
                             for g in generation_stats),
            'final_perplexity': generation_stats[-1]['best_perplexity'] if generation_stats else float('inf'),
            'avg_generation_time': np.mean([g['duration'] for g in generation_stats]),
            'worker_efficiency': np.mean([g['checkpoints_completed'] / self.config.num_workers 
                                        for g in generation_stats])
        }
        
        logger.info("=" * 60)
        logger.info("🎉 SCATTER/GATHER TRAINING COMPLETE!")
        logger.info("=" * 60)
        logger.info(f"Total time: {final_stats['total_time']:.1f}s")
        logger.info(f"Final perplexity: {final_stats['final_perplexity']:.2f}")
        logger.info(f"Worker efficiency: {final_stats['worker_efficiency']:.1%}")
        logger.info(f"Avg generation time: {final_stats['avg_generation_time']:.1f}s")
        
        # Save final model if we have weights
        if base_weights is not None and self.run:
            try:
                # Create a model instance to save
                from focused_roadmap_implementation import FocusedModel
                final_model = FocusedModel(self.config)
                final_model.load_state_dict(base_weights)
                mlflow.pytorch.log_model(final_model, "scatter_gather_model")
            except Exception as e:
                logger.warning(f"Failed to save model to MLflow: {e}")
                # Continue without failing the entire run
        
        # End MLflow run
        if self.run:
            mlflow.log_metrics({
                'final_perplexity': final_stats['final_perplexity'],
                'total_time': final_stats['total_time'],
                'worker_efficiency': final_stats['worker_efficiency']
            })
            mlflow.end_run()
        
        return final_stats


def main():
    """Main entry point"""
    config = ScatterGatherConfig(
        num_workers=4,
        steps_per_checkpoint=25,
        num_generations=12,  # 300 total steps
        gpu_per_worker=0.25,  # For testing on single GPU
    )
    
    orchestrator = ScatterGatherOrchestrator(config)
    results = orchestrator.train()
    
    print(f"\n📊 Final Results:")
    print(f"Total training time: {results['total_time']:.1f}s")
    print(f"Final perplexity: {results['final_perplexity']:.2f}")
    print(f"Worker efficiency: {results['worker_efficiency']:.1%}")
    
    return results


if __name__ == "__main__":
    main()