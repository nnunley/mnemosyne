#!/usr/bin/env python3
"""
Experiment comparing enhanced embeddings vs standard embeddings for SEDD.

This script runs a controlled experiment to evaluate the impact of:
1. Time-adaptive embeddings
2. Task-specific fine-tuning
3. Diffusion-specific dropout
"""

import sys
import os
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from transformers import AutoTokenizer, GPT2Config, GPT2Model
import mlflow
import time
import json
from typing import Dict, List, Tuple
import logging

from src.models.sedd_model import SEDDConfig, SEDDModel
from src.models.sedd_enhanced_embeddings import (
    create_enhanced_sedd_model,
    SEDDEnhancedConfig,
    EmbeddingAdaptationScheduler
)
from src.training.trainer import BaseTrainer
from src.validation.unified_benchmark_validator import BenchmarkConfig, create_unified_validator
from src.data.dataset_loader import create_data_loaders
from src.utils import setup_logging

logger = logging.getLogger(__name__)


class EmbeddingExperimentConfig:
    """Configuration for embedding comparison experiment."""
    
    def __init__(self):
        # Model settings
        self.vocab_size = 50257
        self.hidden_size = 768
        self.num_layers = 6  # Smaller for faster experimentation
        self.num_heads = 12
        self.dropout = 0.1
        
        # Enhanced embedding settings
        self.use_time_adaptive_embeddings = True
        self.freeze_base_embeddings_initially = True
        self.diffusion_dropout = 0.15
        self.adaptation_warmup_steps = 500
        
        # Training settings
        self.batch_size = 8
        self.learning_rate = 5e-5
        self.embedding_lr_multiplier = 0.1  # Lower LR for embeddings
        self.num_steps = 2000
        self.warmup_steps = 200
        self.eval_steps = 100
        self.save_steps = 500
        
        # Experiment settings
        self.num_runs = 3  # Multiple runs for statistical significance
        self.compare_configs = {
            "baseline": {
                "use_enhanced": False,
                "description": "Standard GPT-2 embeddings"
            },
            "time_adaptive": {
                "use_enhanced": True,
                "use_time_adaptive_embeddings": True,
                "freeze_base_embeddings": True,
                "description": "Time-adaptive embeddings with frozen base"
            },
            "time_adaptive_finetune": {
                "use_enhanced": True,
                "use_time_adaptive_embeddings": True,
                "freeze_base_embeddings": False,
                "description": "Time-adaptive embeddings with fine-tuning"
            },
            "full_enhanced": {
                "use_enhanced": True,
                "use_time_adaptive_embeddings": True,
                "freeze_base_embeddings": False,
                "diffusion_dropout": 0.2,
                "description": "All enhancements with higher diffusion dropout"
            }
        }
        
        # Benchmark settings
        self.benchmark_config = BenchmarkConfig(
            enable_humaneval=True,
            enable_mbpp=True,
            enable_gsm8k=True,
            enable_mmlu=True,
            humaneval_problems=3,
            mbpp_problems=3,
            gsm8k_problems=3,
            mmlu_questions=5,
            log_to_mlflow=True,
        )
        
        # MLflow settings
        self.mlflow_experiment_name = "sedd-enhanced-embeddings-experiment"
        self.mlflow_tracking_uri = "http://<gpu-host>:30500"


class EmbeddingExperimentTrainer(BaseTrainer):
    """Trainer for embedding comparison experiment."""
    
    def __init__(self, config, model, train_loader, val_loader, device, experiment_name):
        super().__init__(config, model, train_loader, val_loader, device)
        self.experiment_name = experiment_name
        self.config = config
        
        # Setup optimizer with separate param groups
        self.optimizer = self._create_optimizer()
        
        # Setup embedding adaptation scheduler if using enhanced model
        self.embedding_scheduler = None
        if hasattr(self.model, 'score_network') and hasattr(self.model.score_network, 'time_adaptive_embeddings'):
            self.embedding_scheduler = EmbeddingAdaptationScheduler(
                model=self.model,
                warmup_steps=config.adaptation_warmup_steps,
                embedding_lr_multiplier=config.embedding_lr_multiplier,
            )
        
        # Create tokenizer for validation
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Create benchmark validator
        self.validator = create_unified_validator(
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
            config=config.benchmark_config,
        )
        
        # Metrics tracking
        self.metrics_history = {
            "train_loss": [],
            "val_loss": [],
            "val_perplexity": [],
            "generation_quality": [],
            "benchmark_scores": [],
        }
        
    def _create_optimizer(self):
        """Create optimizer with separate param groups for embeddings."""
        # Separate parameters into groups
        embedding_params = []
        other_params = []
        
        for name, param in self.model.named_parameters():
            if 'embedding' in name.lower() or 'embed' in name.lower():
                embedding_params.append(param)
            else:
                other_params.append(param)
        
        # Create optimizer with different learning rates
        optimizer = torch.optim.AdamW([
            {
                'params': other_params,
                'lr': self.config.learning_rate,
                'initial_lr': self.config.learning_rate,
                'name': 'main'
            },
            {
                'params': embedding_params,
                'lr': self.config.learning_rate * self.config.embedding_lr_multiplier,
                'initial_lr': self.config.learning_rate * self.config.embedding_lr_multiplier,
                'name': 'embedding'
            }
        ])
        
        return optimizer
    
    def train_step(self, batch):
        """Single training step with enhanced metrics."""
        self.model.train()
        
        # Move batch to device
        input_ids = batch['input_ids'].to(self.device)
        attention_mask = batch.get('attention_mask', None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        
        # Forward pass
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=input_ids,
            return_dict=True
        )
        
        loss = outputs['loss']
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        
        self.optimizer.step()
        
        # Update embedding scheduler
        if self.embedding_scheduler is not None:
            self.embedding_scheduler.step(self.optimizer)
        
        return {
            'loss': loss.item(),
            'lr': self.optimizer.param_groups[0]['lr'],
            'embedding_lr': self.optimizer.param_groups[1]['lr'] if len(self.optimizer.param_groups) > 1 else 0,
        }
    
    def evaluate(self):
        """Comprehensive evaluation including generation quality."""
        self.model.eval()
        
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            # Compute validation loss
            for batch in self.val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch.get('attention_mask', None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=input_ids,
                    return_dict=True
                )
                
                total_loss += outputs['loss'].item()
                num_batches += 1
            
            avg_loss = total_loss / num_batches if num_batches > 0 else 0
            perplexity = np.exp(avg_loss)
            
            # Test generation quality on specific tasks
            generation_metrics = self._test_generation_quality()
            
        return {
            'val_loss': avg_loss,
            'val_perplexity': perplexity,
            **generation_metrics
        }
    
    def _test_generation_quality(self):
        """Test generation quality on specific tasks."""
        test_prompts = [
            "def fibonacci(n):",
            "The quick brown fox",
            "import numpy as np\n",
        ]
        
        total_score = 0
        
        for prompt in test_prompts:
            tokens = self.tokenizer(prompt, return_tensors='pt')['input_ids'].to(self.device)
            
            # Generate completion
            with torch.no_grad():
                generated = self.model.generate(
                    input_ids=tokens,
                    max_length=50,
                    do_sample=True,
                    return_dict=True
                )
            
            # Decode and evaluate (simple length-based score for now)
            generated_text = self.tokenizer.decode(generated['sequences'][0], skip_special_tokens=True)
            
            # Simple quality score based on coherence (you could use more sophisticated metrics)
            score = len(generated_text.strip()) / 50.0  # Normalize by max length
            total_score += score
        
        return {
            'generation_quality': total_score / len(test_prompts)
        }
    
    def run_benchmarks(self):
        """Run comprehensive benchmarks."""
        logger.info(f"Running benchmarks for {self.experiment_name}")
        
        benchmark_results = self.validator.run_all_benchmarks()
        
        # Extract key metrics
        key_metrics = {
            'humaneval_pass_at_1': benchmark_results.get('humaneval_pass_at_1', 0),
            'mbpp_solve_rate': benchmark_results.get('mbpp_solve_rate', 0),
            'gsm8k_accuracy': benchmark_results.get('gsm8k_accuracy', 0),
            'mmlu_accuracy': benchmark_results.get('mmlu_accuracy', 0),
            'overall_benchmark_score': benchmark_results.get('overall_benchmark_score', 0),
        }
        
        return key_metrics
    
    def train(self, num_steps):
        """Full training loop with periodic evaluation."""
        logger.info(f"Starting training for {self.experiment_name}")
        
        step = 0
        train_iter = iter(self.train_loader)
        
        for step in range(num_steps):
            # Get next batch
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_loader)
                batch = next(train_iter)
            
            # Training step
            train_metrics = self.train_step(batch)
            self.metrics_history['train_loss'].append(train_metrics['loss'])
            
            # Logging
            if step % 10 == 0:
                logger.info(
                    f"Step {step}/{num_steps} - Loss: {train_metrics['loss']:.4f}, "
                    f"LR: {train_metrics['lr']:.6f}, Embed LR: {train_metrics['embedding_lr']:.6f}"
                )
                
                # Log to MLflow
                mlflow.log_metrics({
                    f"{self.experiment_name}/train_loss": train_metrics['loss'],
                    f"{self.experiment_name}/lr": train_metrics['lr'],
                    f"{self.experiment_name}/embedding_lr": train_metrics['embedding_lr'],
                }, step=step)
            
            # Evaluation
            if step > 0 and step % self.config.eval_steps == 0:
                eval_metrics = self.evaluate()
                self.metrics_history['val_loss'].append(eval_metrics['val_loss'])
                self.metrics_history['val_perplexity'].append(eval_metrics['val_perplexity'])
                self.metrics_history['generation_quality'].append(eval_metrics['generation_quality'])
                
                logger.info(
                    f"Evaluation at step {step} - Loss: {eval_metrics['val_loss']:.4f}, "
                    f"Perplexity: {eval_metrics['val_perplexity']:.2f}, "
                    f"Gen Quality: {eval_metrics['generation_quality']:.3f}"
                )
                
                # Log to MLflow
                mlflow.log_metrics({
                    f"{self.experiment_name}/val_loss": eval_metrics['val_loss'],
                    f"{self.experiment_name}/val_perplexity": eval_metrics['val_perplexity'],
                    f"{self.experiment_name}/generation_quality": eval_metrics['generation_quality'],
                }, step=step)
            
            # Run benchmarks at specific intervals
            if step > 0 and step % (self.config.eval_steps * 5) == 0:
                benchmark_metrics = self.run_benchmarks()
                self.metrics_history['benchmark_scores'].append(benchmark_metrics)
                
                logger.info(f"Benchmark scores at step {step}:")
                for metric, value in benchmark_metrics.items():
                    logger.info(f"  {metric}: {value:.3f}")
                    mlflow.log_metric(f"{self.experiment_name}/{metric}", value, step=step)
        
        # Final benchmarks
        logger.info("Running final benchmarks...")
        final_benchmarks = self.run_benchmarks()
        self.metrics_history['final_benchmarks'] = final_benchmarks
        
        return self.metrics_history


def create_model_variant(config: EmbeddingExperimentConfig, variant_config: dict):
    """Create a model variant based on configuration."""
    # Base SEDD config
    sedd_config = SEDDConfig(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        dropout=config.dropout,
    )
    
    # Create base model
    model = SEDDModel(sedd_config)
    
    # Apply enhancements if specified
    if variant_config.get('use_enhanced', False):
        enhanced_config = SEDDEnhancedConfig(
            base_config=sedd_config.__dict__,
            use_time_adaptive_embeddings=variant_config.get('use_time_adaptive_embeddings', True),
            freeze_base_embeddings=variant_config.get('freeze_base_embeddings', False),
            diffusion_dropout=variant_config.get('diffusion_dropout', config.diffusion_dropout),
            adaptation_warmup_steps=config.adaptation_warmup_steps,
        )
        
        model = create_enhanced_sedd_model(model, enhanced_config)
    
    return model


def run_experiment():
    """Run the complete embedding comparison experiment."""
    setup_logging()
    config = EmbeddingExperimentConfig()
    
    # Setup MLflow
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)
    
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Create data loaders
    logger.info("Creating data loaders...")
    train_loader, val_loader = create_data_loaders(
        dataset_name="wikitext",
        tokenizer_name="gpt2",
        batch_size=config.batch_size,
        max_length=512,
        num_workers=4,
    )
    
    results = {}
    
    with mlflow.start_run(run_name="embedding_comparison_experiment"):
        # Log experiment configuration
        mlflow.log_params({
            "num_steps": config.num_steps,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "num_runs": config.num_runs,
            "model_layers": config.num_layers,
        })
        
        # Run experiment for each variant
        for variant_name, variant_config in config.compare_configs.items():
            logger.info(f"\n{'='*60}")
            logger.info(f"Testing variant: {variant_name}")
            logger.info(f"Description: {variant_config['description']}")
            logger.info(f"{'='*60}")
            
            variant_results = []
            
            # Multiple runs for statistical significance
            for run_idx in range(config.num_runs):
                logger.info(f"\nRun {run_idx + 1}/{config.num_runs}")
                
                # Create model
                model = create_model_variant(config, variant_config)
                model = model.to(device)
                
                # Create trainer
                trainer = EmbeddingExperimentTrainer(
                    config=config,
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    device=device,
                    experiment_name=f"{variant_name}_run{run_idx}"
                )
                
                # Train model
                run_results = trainer.train(config.num_steps)
                variant_results.append(run_results)
                
                # Clean up
                del model
                del trainer
                torch.cuda.empty_cache()
            
            # Aggregate results
            results[variant_name] = aggregate_results(variant_results)
        
        # Compare and analyze results
        analysis = analyze_results(results)
        
        # Log final comparison
        logger.info("\n" + "="*80)
        logger.info("EXPERIMENT RESULTS SUMMARY")
        logger.info("="*80)
        
        for variant_name, variant_results in results.items():
            logger.info(f"\n{variant_name} ({config.compare_configs[variant_name]['description']}):")
            logger.info(f"  Final Perplexity: {variant_results['final_perplexity']:.2f} ± {variant_results['perplexity_std']:.2f}")
            logger.info(f"  Overall Benchmark: {variant_results['final_benchmark_score']:.3f} ± {variant_results['benchmark_std']:.3f}")
            logger.info(f"  HumanEval Pass@1: {variant_results['humaneval_score']:.3f}")
            logger.info(f"  MBPP Solve Rate: {variant_results['mbpp_score']:.3f}")
            logger.info(f"  GSM8K Accuracy: {variant_results['gsm8k_score']:.3f}")
            logger.info(f"  MMLU Accuracy: {variant_results['mmlu_score']:.3f}")
        
        # Log best variant
        best_variant = analysis['best_variant']
        improvement = analysis['improvement_over_baseline']
        logger.info(f"\n🏆 Best Variant: {best_variant}")
        logger.info(f"📈 Improvement over baseline: {improvement:.1f}%")
        
        # Save detailed results
        save_experiment_results(results, analysis, config)
        
        # Log artifacts
        mlflow.log_artifact("experiment_results.json")
        
    return results, analysis


def aggregate_results(variant_results: List[Dict]) -> Dict:
    """Aggregate results from multiple runs."""
    aggregated = {}
    
    # Get final metrics from each run
    final_perplexities = [r['val_perplexity'][-1] for r in variant_results if r['val_perplexity']]
    final_benchmarks = [r['final_benchmarks']['overall_benchmark_score'] for r in variant_results]
    
    aggregated['final_perplexity'] = np.mean(final_perplexities)
    aggregated['perplexity_std'] = np.std(final_perplexities)
    aggregated['final_benchmark_score'] = np.mean(final_benchmarks)
    aggregated['benchmark_std'] = np.std([r['final_benchmarks']['overall_benchmark_score'] for r in variant_results])
    
    # Individual benchmark scores
    for metric in ['humaneval_pass_at_1', 'mbpp_solve_rate', 'gsm8k_accuracy', 'mmlu_accuracy']:
        scores = [r['final_benchmarks'].get(metric, 0) for r in variant_results]
        aggregated[f"{metric.split('_')[0]}_score"] = np.mean(scores)
    
    # Training curves
    aggregated['train_loss_curve'] = np.mean([r['train_loss'] for r in variant_results], axis=0).tolist()
    aggregated['val_loss_curve'] = np.mean([r['val_loss'] for r in variant_results], axis=0).tolist()
    
    return aggregated


def analyze_results(results: Dict) -> Dict:
    """Analyze and compare results across variants."""
    analysis = {}
    
    # Find best variant by benchmark score
    best_score = -1
    best_variant = None
    baseline_score = results['baseline']['final_benchmark_score']
    
    for variant_name, variant_results in results.items():
        score = variant_results['final_benchmark_score']
        if score > best_score:
            best_score = score
            best_variant = variant_name
    
    analysis['best_variant'] = best_variant
    analysis['best_score'] = best_score
    analysis['improvement_over_baseline'] = ((best_score - baseline_score) / baseline_score) * 100
    
    # Statistical significance test (simple t-test would be better with more runs)
    analysis['significant_improvement'] = best_score > baseline_score * 1.05  # 5% improvement threshold
    
    return analysis


def save_experiment_results(results: Dict, analysis: Dict, config: EmbeddingExperimentConfig):
    """Save detailed experiment results to file."""
    experiment_data = {
        'config': config.__dict__,
        'results': results,
        'analysis': analysis,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    
    with open('experiment_results.json', 'w') as f:
        json.dump(experiment_data, f, indent=2, default=str)
    
    logger.info("Experiment results saved to experiment_results.json")


if __name__ == "__main__":
    results, analysis = run_experiment()
    
    print("\n" + "="*80)
    print("EXPERIMENT COMPLETED")
    print("="*80)
    print(f"Best variant: {analysis['best_variant']}")
    print(f"Improvement: {analysis['improvement_over_baseline']:.1f}%")
    print("\nDetailed results saved to experiment_results.json")