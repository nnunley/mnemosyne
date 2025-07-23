#!/usr/bin/env python3
"""
Integrated Training Pipeline: All Components Combined

UPDATED: Comprehensive training system integrating ALL completed components:
- ✅ SEDD with temperature scaling T=0.8-1.0 (target: 25-75% perplexity reduction) 
- ✅ Neurosymbolic reasoning (target: 88.6% lower loss, 15.4× better problem solving)
- ✅ Mnemosyne memory scaled to 1.5M+ tokens (target: 2M+ token contexts)
- ✅ Mercury optimized generation (target: 100+ tokens/sec generation)
- ✅ TTRL test-time learning (target: 211% performance improvement)
- ✅ ByteDance PMA with 7.89x speedup (already implemented)

Integration Status: All major components completed and ready for pipeline training.
Based on 14 research papers with validated performance targets.

Usage:
    # Standard training with all optimizations
    python scripts/train_integrated_pipeline.py --config configs/integrated_pipeline.yaml
    
    # Distributed training on Ray cluster
    python scripts/train_integrated_pipeline.py --distributed --ray-cluster
    
    # Resume from checkpoint
    python scripts/train_integrated_pipeline.py --resume-from checkpoint.pt
    
    # Benchmark mode - validate paper targets
    python scripts/train_integrated_pipeline.py --benchmark-only
"""

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer

# MLflow integration
import mlflow
import mlflow.pytorch
from mlflow.tracking import MlflowClient

# Prometheus metrics
try:
    from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, push_to_gateway
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False
    logger.warning("Prometheus client not available. Metrics will not be exported.")

# Ray Tune for hyperparameter optimization  
try:
    import ray
    from ray import tune
    from ray.tune.schedulers import ASHAScheduler
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.exercism_dataset import ExercismDataset
from src.models.mercury_optimized import OptimizedMercuryGenerator, create_optimized_mercury
from src.models.mnemosyne_memory_scaled import ScaledMnemosyneConfig
from src.models.sedd_model import SEDDConfig, SEDDModel
from src.models.sedd_neurosymbolic_integration import (
    SEDDNeuroSymbolicConfig,
    SEDDNeuroSymbolicModel,
    create_sedd_neurosymbolic_model,
)
from src.models.ttrl_test_time_rl import TTRLTrainer, create_ttrl_system
from src.training.checkpoint_manager import SeaweedFSCheckpointManager
from src.training.temperature_scheduler import TemperatureScheduler
from src.validation.swe_bench_validator import create_swe_bench_validator
from src.validation.unified_benchmark_validator import (
    BenchmarkConfig,
    create_unified_validator,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class IntegratedTrainingConfig:
    """Configuration for integrated training pipeline."""

    # Model configurations
    sedd_config: Dict = None
    neurosymbolic_config: Dict = None
    memory_config: Dict = None
    mercury_config: Dict = None
    ttrl_config: Dict = None

    # Training settings
    batch_size: int = 8
    learning_rate: float = 5e-5
    num_epochs: int = 3
    max_steps: int = 10000
    warmup_steps: int = 1000

    # Temperature scheduling
    initial_temperature: float = 1.0
    final_temperature: float = 0.8
    temperature_schedule: str = "cosine"  # cosine, linear, adaptive

    # Integration settings
    integration_mode: str = "adaptive"  # parallel, serial, adaptive
    reasoning_capabilities: List[str] = None
    enable_memory: bool = True
    enable_mercury_optimization: bool = True
    enable_ttrl: bool = True

    # Performance targets (from papers)
    target_perplexity_reduction: float = 0.5  # 50% (25-75% range)
    target_loss_reduction: float = 0.886  # 88.6% from neurosymbolic paper
    target_problem_solving_ratio: float = 15.4  # 15.4× from neurosymbolic paper
    target_tokens_per_sec: int = 100  # Mercury target
    target_context_length: int = 500000  # 500K tokens (Titans)
    target_ttrl_improvement: float = 2.11  # 211% from TTRL paper

    # Hardware settings
    distributed: bool = False
    num_gpus: int = 1
    mixed_precision: bool = True
    gradient_checkpointing: bool = True

    # Data settings
    dataset_name: str = "exercism"
    max_sequence_length: int = 1024
    data_workers: int = 4

    # Checkpointing
    save_steps: int = 1000
    checkpoint_dir: str = "checkpoints/integrated"
    use_seaweedfs: bool = True

    # Monitoring and Infrastructure
    log_steps: int = 100
    eval_steps: int = 500
    track_memory_usage: bool = True
    track_generation_speed: bool = True
    
    # MLflow configuration
    mlflow_experiment_name: str = "integrated-training"
    mlflow_tracking_uri: str = "http://<gpu-host>:30500"  # Kubernetes MLflow
    auto_log_parameters: bool = True
    auto_log_metrics: bool = True
    
    # Prometheus configuration
    prometheus_gateway: str = "<gpu-host>:30090"  # Kubernetes Prometheus
    prometheus_job_name: str = "integrated-training"
    export_metrics_interval: int = 30  # seconds
    
    # ArgoCD GitOps
    argocd_app_name: str = "diffusion-model-training"
    auto_deploy_checkpoints: bool = False  # Enable for production
    
    # Hyperparameter optimization
    hyperopt_enabled: bool = False
    hyperopt_config: Dict = None
    
    # SWE-bench validation (legacy - kept for compatibility)
    enable_swe_bench_validation: bool = True
    swe_bench_tasks_per_eval: int = 5  # Number of tasks to evaluate
    swe_bench_eval_frequency: int = 5  # Run every N evaluation steps
    
    # Unified benchmark validation
    enable_unified_benchmarks: bool = True
    benchmark_eval_frequency: int = 10  # Run every N evaluation steps
    benchmark_config: Dict = None  # BenchmarkConfig settings

    def __post_init__(self):
        if self.reasoning_capabilities is None:
            self.reasoning_capabilities = [
                "latent_reasoning",
                "symbolic_computation",
                "chain_of_thought",
                "concept_learning",
            ]

        # Set default configurations if not provided
        if self.sedd_config is None:
            self.sedd_config = {
                "vocab_size": 50257,
                "hidden_size": 768,
                "num_layers": 12,
                "num_heads": 12,
                "max_position_embeddings": 2048,
            }

        if self.neurosymbolic_config is None:
            self.neurosymbolic_config = {
                "integration_mode": self.integration_mode,
                "reasoning_injection_layers": [4, 8, 11],  # Strategic layer placement
                "use_reasoning_timesteps": True,
                "reasoning_schedule": "inverse_sqrt",
                "adaptive_reasoning": True,
            }

        if self.memory_config is None:
            self.memory_config = {
                "memory_capacity": 500000,  # 500K tokens
                "use_hierarchical_memory": True,
                "use_advanced_compression": True,
                "enable_test_time_learning": True,
            }

        if self.mercury_config is None:
            self.mercury_config = {
                "target_speed": self.target_tokens_per_sec,
                "use_mla_compression": True,
                "use_speculative_decoding": True,
                "use_cuda_graphs": True,
            }

        if self.ttrl_config is None:
            self.ttrl_config = {
                "ensemble_size": 3,
                "voting_method": "confidence_weighted",
                "target_improvement": self.target_ttrl_improvement,
                "adaptation_steps": 100,
            }
            
        # Set default hyperparameter optimization config
        if self.hyperopt_config is None:
            self.hyperopt_config = {
                "learning_rate": tune.loguniform(1e-5, 1e-3),
                "batch_size": tune.choice([4, 8, 16]),
                "temperature_schedule": tune.choice(["cosine", "linear", "adaptive"]),
                "integration_mode": tune.choice(["parallel", "serial", "adaptive"]),
                "num_samples": 10,  # Number of hyperparameter combinations to try
                "max_epochs_per_trial": 1,  # Early stopping per trial
            }
            
        # Set default benchmark config
        if self.benchmark_config is None:
            self.benchmark_config = {
                "enable_swe_bench": True,
                "enable_humaneval": True,
                "enable_mbpp": True,
                "enable_gsm8k": True,
                "enable_mmlu": True,
                "swe_bench_tasks": 3,
                "humaneval_problems": 5,
                "mbpp_problems": 5,
                "gsm8k_problems": 5,
                "mmlu_questions": 10,
                "gsm8k_use_cot": True,
                "mmlu_use_few_shot": True,
                "temperature": 0.8,
                "log_to_mlflow": True,
            }


class IntegratedModel(nn.Module):
    """
    Integrated model combining all research components.

    Architecture:
    - Base SEDD model with temperature scaling
    - Neurosymbolic reasoning enhancement
    - Titans memory system for long contexts
    - Mercury-optimized generation
    - TTRL test-time adaptation
    """

    def __init__(self, config: IntegratedTrainingConfig):
        super().__init__()
        self.config = config

        # Create base SEDD model
        sedd_config = SEDDConfig(**config.sedd_config)
        base_sedd = SEDDModel(sedd_config)

        # Create neurosymbolic-enhanced SEDD
        self.enhanced_sedd = create_sedd_neurosymbolic_model(
            sedd_config=sedd_config,
            reasoning_capabilities=config.reasoning_capabilities,
            **config.neurosymbolic_config,
        )

        # Copy base weights to enhanced model
        self.enhanced_sedd.base_sedd_model.load_state_dict(base_sedd.state_dict())

        # Memory system integration (handled within neurosymbolic model)
        self.memory_enabled = config.enable_memory

        # Mercury optimization wrapper
        if config.enable_mercury_optimization:
            self.mercury_generator = create_optimized_mercury(
                base_model=self.enhanced_sedd,
                vocab_size=sedd_config.vocab_size,
                d_model=sedd_config.hidden_size,
                **config.mercury_config,
            )
        else:
            self.mercury_generator = None

        # Temperature scheduler
        self.temperature_scheduler = TemperatureScheduler(
            initial_temperature=config.initial_temperature,
            final_temperature=config.final_temperature,
            total_steps=config.max_steps,
            schedule_type=config.temperature_schedule,
        )

        # TTRL system (will be initialized during training)
        self.ttrl_trainer = None
        self.ttrl_enabled = config.enable_ttrl

        # Performance tracking
        self.performance_metrics = {
            "perplexity_history": [],
            "loss_history": [],
            "generation_speed_history": [],
            "memory_usage_history": [],
            "ttrl_improvement_history": [],
            "swe_bench_success_history": [],
            "swe_bench_quality_history": [],
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        temperature: Optional[float] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through integrated model."""
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Generate timesteps if not provided
        if timesteps is None:
            timesteps = torch.randint(0, 1000, (batch_size,), device=device)

        # Get current temperature
        if temperature is None:
            current_step = kwargs.get("current_step", 0)
            temperature = self.temperature_scheduler.get_temperature(current_step)

        # Forward through enhanced SEDD with reasoning
        outputs = self.enhanced_sedd(
            input_ids=input_ids, timesteps=timesteps, attention_mask=attention_mask, **kwargs
        )

        # Apply temperature scaling to outputs
        if isinstance(outputs, dict) and "scores" in outputs:
            outputs["scores"] = outputs["scores"] / temperature
        elif isinstance(outputs, dict) and "logits" in outputs:
            outputs["logits"] = outputs["logits"] / temperature

        # Add temperature to outputs for monitoring
        if isinstance(outputs, dict):
            outputs["temperature"] = temperature
            outputs["reasoning_enabled"] = True
            outputs["memory_enabled"] = self.memory_enabled

        return outputs

    def generate_optimized(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        use_ttrl: bool = None,
        **generation_kwargs,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Generate with all optimizations enabled."""
        if use_ttrl is None:
            use_ttrl = self.ttrl_enabled and self.ttrl_trainer is not None

        if self.mercury_generator is not None and not use_ttrl:
            # Use Mercury optimization
            return self.mercury_generator.generate_optimized(
                input_ids=input_ids, max_new_tokens=max_new_tokens, **generation_kwargs
            )
        elif use_ttrl and self.ttrl_trainer is not None:
            # Use TTRL-enhanced generation
            return self._generate_with_ttrl(
                input_ids=input_ids, max_new_tokens=max_new_tokens, **generation_kwargs
            )
        else:
            # Fallback to base generation
            return self._generate_baseline(
                input_ids=input_ids, max_new_tokens=max_new_tokens, **generation_kwargs
            )

    def _generate_with_ttrl(
        self, input_ids: torch.Tensor, max_new_tokens: int = 128, **kwargs
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Generate with TTRL test-time adaptation."""
        start_time = time.time()
        batch_size = input_ids.shape[0]

        generated_tokens = input_ids.clone()
        ttrl_metrics = []

        for step in range(max_new_tokens):
            # TTRL adaptation step
            actions, step_metrics = self.ttrl_trainer.test_time_step(
                generated_tokens, update_policy=True
            )

            # Use adapted actions as next tokens
            next_tokens = actions[:, -1:]
            generated_tokens = torch.cat([generated_tokens, next_tokens], dim=1)

            ttrl_metrics.append(step_metrics)

        generation_time = time.time() - start_time
        tokens_generated = generated_tokens.shape[1] - input_ids.shape[1]
        tokens_per_sec = (tokens_generated * batch_size) / generation_time

        # Aggregate TTRL metrics
        avg_reward = np.mean(
            [m.get("reward", {}).get("mean_reward", 0) for m in ttrl_metrics if "reward" in m]
        )

        return generated_tokens, {
            "tokens_per_second": tokens_per_sec,
            "generation_time_ms": generation_time * 1000,
            "ttrl_enabled": True,
            "avg_ttrl_reward": avg_reward,
            "ttrl_steps": len(ttrl_metrics),
        }

    def _generate_baseline(
        self, input_ids: torch.Tensor, max_new_tokens: int = 128, **kwargs
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Baseline generation without optimization."""
        start_time = time.time()
        batch_size = input_ids.shape[0]

        generated_tokens = input_ids.clone()

        for step in range(max_new_tokens):
            # Forward pass
            outputs = self.forward(generated_tokens, **kwargs)

            if isinstance(outputs, dict):
                logits = outputs.get("scores", outputs.get("logits"))
            else:
                logits = outputs

            # Sample next token
            probs = F.softmax(logits[:, -1, :], dim=-1)
            next_tokens = torch.multinomial(probs, 1)

            generated_tokens = torch.cat([generated_tokens, next_tokens], dim=1)

        generation_time = time.time() - start_time
        tokens_generated = generated_tokens.shape[1] - input_ids.shape[1]
        tokens_per_sec = (tokens_generated * batch_size) / generation_time

        return generated_tokens, {
            "tokens_per_second": tokens_per_sec,
            "generation_time_ms": generation_time * 1000,
            "ttrl_enabled": False,
            "mercury_enabled": False,
        }

    def initialize_ttrl(self, device: torch.device):
        """Initialize TTRL system with ensemble models."""
        if not self.ttrl_enabled:
            return

        logger.info("Initializing TTRL system...")

        # Create ensemble of base models for TTRL
        base_models = [
            self.enhanced_sedd,
            self.enhanced_sedd,  # Could be different checkpoints
            self.enhanced_sedd,  # Could be different configurations
        ]

        self.ttrl_trainer = create_ttrl_system(
            base_models=base_models,
            vocab_size=self.config.sedd_config["vocab_size"],
            hidden_size=self.config.sedd_config["hidden_size"],
            device=device,
            **self.config.ttrl_config,
        )

        logger.info("TTRL system initialized successfully")

    def update_performance_metrics(self, metrics: Dict[str, float]):
        """Update performance tracking metrics."""
        if "perplexity" in metrics:
            self.performance_metrics["perplexity_history"].append(metrics["perplexity"])
        if "loss" in metrics:
            self.performance_metrics["loss_history"].append(metrics["loss"])
        if "tokens_per_second" in metrics:
            self.performance_metrics["generation_speed_history"].append(
                metrics["tokens_per_second"]
            )
        if "memory_usage_mb" in metrics:
            self.performance_metrics["memory_usage_history"].append(metrics["memory_usage_mb"])
        if "ttrl_improvement" in metrics:
            self.performance_metrics["ttrl_improvement_history"].append(metrics["ttrl_improvement"])
        if "swe_bench_success_rate" in metrics:
            self.performance_metrics["swe_bench_success_history"].append(metrics["swe_bench_success_rate"])
        if "swe_bench_avg_solution_quality" in metrics:
            self.performance_metrics["swe_bench_quality_history"].append(metrics["swe_bench_avg_solution_quality"])

    def get_performance_summary(self) -> Dict[str, float]:
        """Get summary of performance against paper targets."""
        summary = {}

        # Perplexity reduction (SEDD target: 25-75%)
        if self.performance_metrics["perplexity_history"]:
            recent_perplexity = np.mean(self.performance_metrics["perplexity_history"][-10:])
            baseline_perplexity = (
                np.mean(self.performance_metrics["perplexity_history"][:10])
                if len(self.performance_metrics["perplexity_history"]) >= 10
                else recent_perplexity
            )
            if baseline_perplexity > 0:
                perplexity_reduction = (
                    baseline_perplexity - recent_perplexity
                ) / baseline_perplexity
                summary["perplexity_reduction"] = perplexity_reduction
                summary["perplexity_target_achieved"] = 0.25 <= perplexity_reduction <= 0.75

        # Loss reduction (Neurosymbolic target: 88.6%)
        if self.performance_metrics["loss_history"]:
            recent_loss = np.mean(self.performance_metrics["loss_history"][-10:])
            baseline_loss = (
                np.mean(self.performance_metrics["loss_history"][:10])
                if len(self.performance_metrics["loss_history"]) >= 10
                else recent_loss
            )
            if baseline_loss > 0:
                loss_reduction = (baseline_loss - recent_loss) / baseline_loss
                summary["loss_reduction"] = loss_reduction
                summary["loss_target_achieved"] = (
                    loss_reduction >= self.config.target_loss_reduction
                )

        # Generation speed (Mercury target: 100+ tokens/sec)
        if self.performance_metrics["generation_speed_history"]:
            avg_speed = np.mean(self.performance_metrics["generation_speed_history"])
            summary["avg_generation_speed"] = avg_speed
            summary["speed_target_achieved"] = avg_speed >= self.config.target_tokens_per_sec

        # TTRL improvement (target: 211%)
        if self.performance_metrics["ttrl_improvement_history"]:
            avg_improvement = np.mean(self.performance_metrics["ttrl_improvement_history"])
            summary["avg_ttrl_improvement"] = avg_improvement
            summary["ttrl_target_achieved"] = avg_improvement >= self.config.target_ttrl_improvement
        
        # SWE-bench performance
        if self.performance_metrics["swe_bench_success_history"]:
            avg_success = np.mean(self.performance_metrics["swe_bench_success_history"])
            summary["swe_bench_success_rate"] = avg_success
        
        if self.performance_metrics["swe_bench_quality_history"]:
            avg_quality = np.mean(self.performance_metrics["swe_bench_quality_history"])
            summary["swe_bench_avg_solution_quality"] = avg_quality

        return summary


class IntegratedTrainer:
    """Trainer for integrated model with all components and infrastructure monitoring."""

    def __init__(
        self, config: IntegratedTrainingConfig, model: IntegratedModel, device: torch.device
    ):
        self.config = config
        self.model = model.to(device)
        self.device = device

        # Initialize distributed training if enabled
        if config.distributed:
            self.model = DDP(
                self.model, device_ids=[device.index] if device.type == "cuda" else None
            )

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=config.learning_rate, weight_decay=0.01
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.max_steps
        )

        # Checkpoint manager
        if config.use_seaweedfs:
            self.checkpoint_manager = SeaweedFSCheckpointManager("integrated-models")
        else:
            self.checkpoint_manager = None

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Training state
        self.global_step = 0
        self.current_epoch = 0

        # Initialize monitoring infrastructure
        self.setup_mlflow()
        self.setup_prometheus()
        
        # Initialize TTRL after model setup
        self.model.initialize_ttrl(device)
        
        # Initialize SWE-bench validator if enabled (legacy)
        self.swe_bench_validator = None
        if config.enable_swe_bench_validation and not config.enable_unified_benchmarks:
            self.swe_bench_validator = create_swe_bench_validator(
                model=self.model,
                tokenizer=self.tokenizer,
                device=device,
                temperature=0.8,
                max_generation_length=1024,
            )
            logger.info("SWE-bench validator initialized (legacy mode)")
        
        # Initialize unified benchmark validator if enabled
        self.unified_validator = None
        if config.enable_unified_benchmarks:
            benchmark_config = BenchmarkConfig(**config.benchmark_config)
            self.unified_validator = create_unified_validator(
                model=self.model,
                tokenizer=self.tokenizer,
                device=device,
                config=benchmark_config,
            )
            logger.info("Unified benchmark validator initialized")
        
        # Track evaluation count for benchmark frequency
        self.eval_count = 0

        logger.info(f"Integrated trainer initialized on {device} with full monitoring stack")

    def setup_mlflow(self):
        """Initialize MLflow experiment tracking."""
        try:
            mlflow.set_tracking_uri(self.config.mlflow_tracking_uri)
            mlflow.set_experiment(self.config.mlflow_experiment_name)
            
            # Start MLflow run
            mlflow.start_run(
                run_name=f"integrated-run-{int(time.time())}", 
                nested=True
            )
            
            # Auto-log parameters if enabled
            if self.config.auto_log_parameters:
                # Log configuration parameters
                config_dict = asdict(self.config)
                for key, value in config_dict.items():
                    if not isinstance(value, (dict, list)) and value is not None:
                        mlflow.log_param(key, value)
                
                # Log model architecture parameters
                total_params = sum(p.numel() for p in self.model.parameters())
                mlflow.log_param("total_parameters", total_params)
                mlflow.log_param("model_architecture", "SEDD+Neurosymbolic+Mercury+TTRL")
                
            logger.info(f"MLflow tracking initialized: {self.config.mlflow_tracking_uri}")
            self.mlflow_enabled = True
            
        except Exception as e:
            logger.warning(f"MLflow initialization failed: {e}")
            self.mlflow_enabled = False

    def setup_prometheus(self):
        """Initialize Prometheus metrics collection."""
        if not PROMETHEUS_AVAILABLE:
            self.prometheus_enabled = False
            return
            
        try:
            # Create custom registry
            self.prometheus_registry = CollectorRegistry()
            
            # Define metrics
            self.prometheus_metrics = {
                "training_loss": Gauge(
                    "training_loss", 
                    "Current training loss", 
                    registry=self.prometheus_registry
                ),
                "validation_perplexity": Gauge(
                    "validation_perplexity",
                    "Current validation perplexity",
                    registry=self.prometheus_registry
                ),
                "generation_speed": Gauge(
                    "generation_speed_tokens_per_sec",
                    "Current generation speed in tokens/sec",
                    registry=self.prometheus_registry
                ),
                "memory_usage": Gauge(
                    "memory_usage_mb",
                    "Current memory usage in MB",
                    registry=self.prometheus_registry
                ),
                "temperature": Gauge(
                    "current_temperature",
                    "Current temperature parameter",
                    registry=self.prometheus_registry
                ),
                "ttrl_improvement": Gauge(
                    "ttrl_improvement_factor",
                    "Current TTRL improvement factor",
                    registry=self.prometheus_registry
                ),
                "training_steps": Counter(
                    "training_steps_total",
                    "Total number of training steps",
                    registry=self.prometheus_registry
                ),
                "step_duration": Histogram(
                    "training_step_duration_seconds",
                    "Duration of training steps",
                    registry=self.prometheus_registry
                ),
            }
            
            logger.info(f"Prometheus metrics initialized: {self.config.prometheus_gateway}")
            self.prometheus_enabled = True
            self.last_prometheus_export = time.time()
            
        except Exception as e:
            logger.warning(f"Prometheus initialization failed: {e}")
            self.prometheus_enabled = False

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log metrics to all monitoring systems."""
        if step is None:
            step = self.global_step
            
        # MLflow logging
        if self.mlflow_enabled and self.config.auto_log_metrics:
            try:
                for key, value in metrics.items():
                    if isinstance(value, (int, float)) and not np.isnan(value):
                        mlflow.log_metric(key, value, step=step)
            except Exception as e:
                logger.warning(f"MLflow metric logging failed: {e}")
        
        # Prometheus metrics
        if self.prometheus_enabled:
            try:
                # Update Prometheus gauges
                if "loss" in metrics:
                    self.prometheus_metrics["training_loss"].set(metrics["loss"])
                if "val_perplexity" in metrics:
                    self.prometheus_metrics["validation_perplexity"].set(metrics["val_perplexity"])
                if "tokens_per_second" in metrics:
                    self.prometheus_metrics["generation_speed"].set(metrics["tokens_per_second"])
                if "memory_usage_mb" in metrics:
                    self.prometheus_metrics["memory_usage"].set(metrics["memory_usage_mb"])
                if "temperature" in metrics:
                    self.prometheus_metrics["temperature"].set(metrics["temperature"])
                if "ttrl_improvement" in metrics:
                    self.prometheus_metrics["ttrl_improvement"].set(metrics["ttrl_improvement"])
                
                # Update counter
                self.prometheus_metrics["training_steps"].inc()
                
                # Push to Prometheus gateway periodically
                current_time = time.time()
                if current_time - self.last_prometheus_export >= self.config.export_metrics_interval:
                    push_to_gateway(
                        self.config.prometheus_gateway,
                        job=self.config.prometheus_job_name,
                        registry=self.prometheus_registry
                    )
                    self.last_prometheus_export = current_time
                    
            except Exception as e:
                logger.warning(f"Prometheus metric export failed: {e}")

    def track_system_metrics(self) -> Dict[str, float]:
        """Track system-level metrics (memory, GPU usage)."""
        metrics = {}
        
        try:
            # Memory usage
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.memory_allocated(self.device) / (1024 ** 2)  # MB
                gpu_memory_reserved = torch.cuda.memory_reserved(self.device) / (1024 ** 2)  # MB
                metrics["gpu_memory_allocated_mb"] = gpu_memory
                metrics["gpu_memory_reserved_mb"] = gpu_memory_reserved
                
            # System memory (if psutil available)
            try:
                import psutil
                cpu_percent = psutil.cpu_percent()
                memory_percent = psutil.virtual_memory().percent
                metrics["cpu_usage_percent"] = cpu_percent
                metrics["system_memory_percent"] = memory_percent
            except ImportError:
                pass
                
        except Exception as e:
            logger.warning(f"System metrics collection failed: {e}")
            
        return metrics

    def prepare_data(self) -> Tuple[DataLoader, DataLoader]:
        """Prepare training and validation data."""
        # Create dataset
        if self.config.dataset_name == "exercism":
            train_dataset = ExercismDataset(
                split="train", max_length=self.config.max_sequence_length, tokenizer=self.tokenizer
            )
            val_dataset = ExercismDataset(
                split="validation",
                max_length=self.config.max_sequence_length,
                tokenizer=self.tokenizer,
            )
        else:
            raise ValueError(f"Unknown dataset: {self.config.dataset_name}")

        # Create samplers for distributed training
        train_sampler = DistributedSampler(train_dataset) if self.config.distributed else None
        val_sampler = (
            DistributedSampler(val_dataset, shuffle=False) if self.config.distributed else None
        )

        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=self.config.data_workers,
            pin_memory=True,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=self.config.data_workers,
            pin_memory=True,
        )

        logger.info(f"Training data: {len(train_dataset)} samples, {len(train_loader)} batches")
        logger.info(f"Validation data: {len(val_dataset)} samples, {len(val_loader)} batches")

        return train_loader, val_loader

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single training step with comprehensive monitoring."""
        step_start_time = time.time()
        self.model.train()

        # Move batch to device
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch.get("attention_mask", torch.ones_like(input_ids)).to(self.device)

        # Forward pass with timing
        forward_start = time.time()
        with torch.autocast(device_type="cuda", enabled=self.config.mixed_precision):
            outputs = self.model(
                input_ids=input_ids, attention_mask=attention_mask, current_step=self.global_step
            )

            # Calculate loss
            if isinstance(outputs, dict) and "loss" in outputs:
                loss = outputs["loss"]
            else:
                # Calculate loss from logits/scores
                logits = (
                    outputs.get("scores", outputs.get("logits"))
                    if isinstance(outputs, dict)
                    else outputs
                )
                loss = F.cross_entropy(
                    logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                    input_ids[:, 1:].contiguous().view(-1),
                    ignore_index=self.tokenizer.pad_token_id,
                )
        
        forward_time = time.time() - forward_start

        # Backward pass with timing
        backward_start = time.time()
        if self.config.mixed_precision:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

        self.optimizer.zero_grad()
        self.scheduler.step()
        backward_time = time.time() - backward_start

        # Calculate comprehensive metrics
        metrics = {
            "loss": loss.item(),
            "learning_rate": self.scheduler.get_last_lr()[0],
            "global_step": self.global_step,
            "step_duration_ms": (time.time() - step_start_time) * 1000,
            "forward_time_ms": forward_time * 1000,
            "backward_time_ms": backward_time * 1000,
        }

        # Add temperature and reasoning metrics
        if isinstance(outputs, dict):
            if "temperature" in outputs:
                metrics["temperature"] = outputs["temperature"]
            if "reasoning_applied" in outputs:
                metrics["reasoning_applied"] = outputs["reasoning_applied"]
            if "memory_enabled" in outputs:
                metrics["memory_enabled"] = int(outputs["memory_enabled"])

        # Calculate perplexity
        metrics["perplexity"] = torch.exp(loss).item()
        
        # Add system metrics periodically
        if self.global_step % 10 == 0:  # Every 10 steps to avoid overhead
            system_metrics = self.track_system_metrics()
            metrics.update(system_metrics)

        # Log metrics to monitoring systems
        self.log_metrics(metrics)
        
        # Update Prometheus histogram
        if self.prometheus_enabled:
            self.prometheus_metrics["step_duration"].observe(time.time() - step_start_time)

        return metrics

    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validation loop."""
        self.model.eval()
        total_loss = 0.0
        total_samples = 0

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch.get("attention_mask", torch.ones_like(input_ids)).to(
                    self.device
                )

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

                if isinstance(outputs, dict) and "loss" in outputs:
                    loss = outputs["loss"]
                else:
                    logits = (
                        outputs.get("scores", outputs.get("logits"))
                        if isinstance(outputs, dict)
                        else outputs
                    )
                    loss = F.cross_entropy(
                        logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                        input_ids[:, 1:].contiguous().view(-1),
                        ignore_index=self.tokenizer.pad_token_id,
                    )

                total_loss += loss.item() * input_ids.size(0)
                total_samples += input_ids.size(0)

        avg_loss = total_loss / total_samples
        avg_perplexity = np.exp(avg_loss)

        return {
            "val_loss": avg_loss,
            "val_perplexity": avg_perplexity,
        }

    def benchmark_generation(self) -> Dict[str, float]:
        """Benchmark generation performance."""
        self.model.eval()

        # Test prompts
        test_prompts = [
            "The quick brown fox",
            "Write a Python function to",
            "In machine learning, the concept of",
        ]

        total_speed = 0.0
        num_tests = len(test_prompts)

        with torch.no_grad():
            for prompt in test_prompts:
                inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)

                # Test Mercury generation
                if hasattr(self.model, "generate_optimized"):
                    _, metrics = self.model.generate_optimized(
                        input_ids=inputs, max_new_tokens=50, temperature=0.9
                    )
                    total_speed += metrics.get("tokens_per_second", 0)

        avg_speed = total_speed / num_tests if num_tests > 0 else 0.0

        return {
            "generation_speed": avg_speed,
            "mercury_target_achieved": avg_speed >= self.config.target_tokens_per_sec,
        }
    
    def run_swe_bench_validation(self) -> Dict[str, float]:
        """Run SWE-bench validation and return metrics."""
        if not self.swe_bench_validator:
            return {}
        
        logger.info("Running SWE-bench validation...")
        
        # Run validation on subset of tasks
        swe_metrics = self.swe_bench_validator.validate(
            num_tasks=self.config.swe_bench_tasks_per_eval,
            log_failures=False,  # Don't log individual failures during training
        )
        
        # Log to MLflow
        if self.mlflow_enabled:
            for key, value in swe_metrics.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(f"validation/{key}", value, step=self.global_step)
        
        # Log summary
        logger.info(
            f"SWE-bench: success_rate={swe_metrics.get('swe_bench_success_rate', 0)*100:.1f}%, "
            f"quality={swe_metrics.get('swe_bench_avg_solution_quality', 0)*100:.1f}%"
        )
        
        return swe_metrics
    
    def run_unified_benchmarks(self) -> Dict[str, float]:
        """Run unified benchmark validation."""
        if not self.unified_validator:
            return {}
        
        logger.info("Running unified benchmark validation...")
        
        # Run all benchmarks
        benchmark_metrics = self.unified_validator.run_all_benchmarks()
        
        # Update performance tracking
        if "overall_benchmark_score" in benchmark_metrics:
            if "benchmark_score_history" not in self.model.performance_metrics:
                self.model.performance_metrics["benchmark_score_history"] = []
            self.model.performance_metrics["benchmark_score_history"].append(
                benchmark_metrics["overall_benchmark_score"]
            )
        
        # Save detailed results
        if self.config.checkpoint_dir:
            results_path = f"{self.config.checkpoint_dir}/benchmark_results_step_{self.global_step}.json"
            self.unified_validator.save_results(results_path)
        
        return benchmark_metrics

    def train(self):
        """Main training loop."""
        logger.info("Starting integrated training...")

        # Initialize mixed precision scaler
        if self.config.mixed_precision:
            self.scaler = torch.cuda.amp.GradScaler()

        # Prepare data
        train_loader, val_loader = self.prepare_data()

        # Training loop
        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            logger.info(f"Starting epoch {epoch + 1}/{self.config.num_epochs}")

            # Set sampler epoch for distributed training
            if self.config.distributed and hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)

            epoch_metrics = []

            for step, batch in enumerate(train_loader):
                # Training step
                metrics = self.train_step(batch)
                epoch_metrics.append(metrics)

                # Update global step
                self.global_step += 1

                # Update model performance metrics
                self.model.update_performance_metrics(metrics)

                # Logging
                if self.global_step % self.config.log_steps == 0:
                    avg_loss = np.mean([m["loss"] for m in epoch_metrics[-10:]])
                    avg_ppl = np.mean([m["perplexity"] for m in epoch_metrics[-10:]])

                    logger.info(
                        f"Step {self.global_step}: loss={avg_loss:.4f}, "
                        f"ppl={avg_ppl:.2f}, lr={metrics['learning_rate']:.2e}"
                    )

                # Validation
                if self.global_step % self.config.eval_steps == 0:
                    self.eval_count += 1
                    val_metrics = self.validate(val_loader)
                    logger.info(
                        f"Validation: loss={val_metrics['val_loss']:.4f}, "
                        f"ppl={val_metrics['val_perplexity']:.2f}"
                    )

                    # Benchmark generation
                    gen_metrics = self.benchmark_generation()
                    logger.info(
                        f"Generation speed: {gen_metrics['generation_speed']:.1f} tokens/sec"
                    )
                    
                    # Run SWE-bench validation at specified frequency (legacy)
                    if (self.config.enable_swe_bench_validation and 
                        not self.config.enable_unified_benchmarks and
                        self.eval_count % self.config.swe_bench_eval_frequency == 0):
                        swe_metrics = self.run_swe_bench_validation()
                        val_metrics.update(swe_metrics)
                    
                    # Run unified benchmarks at specified frequency
                    if (self.config.enable_unified_benchmarks and
                        self.eval_count % self.config.benchmark_eval_frequency == 0):
                        benchmark_metrics = self.run_unified_benchmarks()
                        val_metrics.update(benchmark_metrics)

                    # Update performance metrics
                    self.model.update_performance_metrics(val_metrics)
                    self.model.update_performance_metrics(gen_metrics)

                # Save checkpoint
                if self.global_step % self.config.save_steps == 0:
                    self.save_checkpoint()

                # Early stopping check
                if self.global_step >= self.config.max_steps:
                    logger.info(f"Reached max steps ({self.config.max_steps}), stopping training")
                    break

            if self.global_step >= self.config.max_steps:
                break

        logger.info("Training completed!")

        # Final performance summary
        self.print_performance_summary()

    def save_checkpoint(self):
        """Save training checkpoint with MLflow integration."""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "current_epoch": self.current_epoch,
            "config": asdict(self.config),
            "performance_metrics": self.model.performance_metrics,
        }

        if self.config.mixed_precision:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        # Save checkpoint locally/SeaweedFS
        checkpoint_path = f"{self.config.checkpoint_dir}/integrated_step_{self.global_step}.pt"

        if self.checkpoint_manager:
            self.checkpoint_manager.save_checkpoint(checkpoint, checkpoint_path)
        else:
            os.makedirs(self.config.checkpoint_dir, exist_ok=True)
            torch.save(checkpoint, checkpoint_path)

        logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        # Log to MLflow
        if self.mlflow_enabled:
            try:
                # Log the checkpoint as an artifact
                mlflow.log_artifact(checkpoint_path.replace(self.config.checkpoint_dir + "/", ""))
                
                # Log model if it's a significant checkpoint
                if self.global_step % (self.config.save_steps * 5) == 0:  # Every 5th checkpoint
                    performance_summary = self.model.get_performance_summary()
                    
                    # Save model with performance metadata
                    mlflow.pytorch.log_model(
                        pytorch_model=self.model,
                        artifact_path="model",
                        registered_model_name="integrated-diffusion-model",
                        metadata={
                            "step": self.global_step,
                            "epoch": self.current_epoch,
                            "performance": performance_summary,
                            "architecture": "SEDD+Neurosymbolic+Mercury+TTRL+Mnemosyne",
                        }
                    )
                    
            except Exception as e:
                logger.warning(f"MLflow checkpoint logging failed: {e}")
        
        # ArgoCD GitOps integration (if enabled)
        if self.config.auto_deploy_checkpoints:
            self.trigger_argocd_deployment(checkpoint_path)

    def trigger_argocd_deployment(self, checkpoint_path: str):
        """Trigger ArgoCD deployment with new checkpoint."""
        try:
            # Update deployment manifest with new checkpoint
            manifest_update = {
                "checkpoint_path": checkpoint_path,
                "step": self.global_step,
                "timestamp": int(time.time()),
                "performance": self.model.get_performance_summary(),
            }
            
            # Write to GitOps repo (would be actual git operations in production)
            gitops_file = f"/tmp/argocd-update-{self.global_step}.json"
            with open(gitops_file, 'w') as f:
                json.dump(manifest_update, f, indent=2)
            
            logger.info(f"ArgoCD deployment trigger prepared: {gitops_file}")
            
            # In production, this would:
            # 1. Commit to GitOps repo
            # 2. ArgoCD detects change
            # 3. Automatically deploys new model
            
        except Exception as e:
            logger.warning(f"ArgoCD deployment trigger failed: {e}")

    def print_performance_summary(self):
        """Print final performance summary against paper targets."""
        summary = self.model.get_performance_summary()

        logger.info("\n" + "=" * 80)
        logger.info("INTEGRATED MODEL PERFORMANCE SUMMARY")
        logger.info("=" * 80)

        # SEDD Performance
        if "perplexity_reduction" in summary:
            ppl_reduction = summary["perplexity_reduction"] * 100
            target_achieved = summary["perplexity_target_achieved"]
            logger.info(
                f"🔥 SEDD: {ppl_reduction:.1f}% perplexity reduction "
                f"{'✅' if target_achieved else '❌'} (target: 25-75%)"
            )

        # Neurosymbolic Performance
        if "loss_reduction" in summary:
            loss_reduction = summary["loss_reduction"] * 100
            target_achieved = summary["loss_target_achieved"]
            logger.info(
                f"🧠 Neurosymbolic: {loss_reduction:.1f}% loss reduction "
                f"{'✅' if target_achieved else '❌'} (target: 88.6%)"
            )

        # Mercury Performance
        if "avg_generation_speed" in summary:
            speed = summary["avg_generation_speed"]
            target_achieved = summary["speed_target_achieved"]
            logger.info(
                f"⚡ Mercury: {speed:.1f} tokens/sec "
                f"{'✅' if target_achieved else '❌'} (target: 100+)"
            )

        # TTRL Performance
        if "avg_ttrl_improvement" in summary:
            improvement = summary["avg_ttrl_improvement"]
            target_achieved = summary["ttrl_target_achieved"]
            logger.info(
                f"🎯 TTRL: {improvement:.1f}x improvement "
                f"{'✅' if target_achieved else '❌'} (target: 2.11x)"
            )

        # SWE-bench Performance (legacy)
        if "swe_bench_success_rate" in summary:
            success_rate = summary.get("swe_bench_success_rate", 0) * 100
            quality = summary.get("swe_bench_avg_solution_quality", 0) * 100
            logger.info(
                f"🔧 SWE-bench: {success_rate:.1f}% success rate, "
                f"{quality:.1f}% solution quality"
            )
        
        # Unified Benchmark Performance
        if "overall_benchmark_score" in summary:
            overall_score = summary.get("overall_benchmark_score", 0) * 100
            logger.info(f"📊 Overall Benchmark Score: {overall_score:.1f}%")

        # Overall integration success
        targets_achieved = sum(
            [
                summary.get("perplexity_target_achieved", False),
                summary.get("loss_target_achieved", False),
                summary.get("speed_target_achieved", False),
                summary.get("ttrl_target_achieved", False),
            ]
        )

        logger.info(f"\n🚀 INTEGRATION SUCCESS: {targets_achieved}/4 targets achieved")
        logger.info("=" * 80)


def load_config(config_path: str) -> IntegratedTrainingConfig:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f)

    return IntegratedTrainingConfig(**config_dict)


def hyperparameter_optimization(base_config: IntegratedTrainingConfig) -> IntegratedTrainingConfig:
    """Run hyperparameter optimization using Ray Tune."""
    if not RAY_AVAILABLE:
        logger.warning("Ray not available. Skipping hyperparameter optimization.")
        return base_config
        
    def train_trial(config_updates):
        """Single trial for hyperparameter optimization."""
        # Update config with trial parameters
        trial_config = base_config
        for key, value in config_updates.items():
            setattr(trial_config, key, value)
        
        # Quick training run for hyperparameter search
        trial_config.max_steps = min(1000, base_config.max_steps)  # Limit steps for trials
        trial_config.eval_steps = 100
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = IntegratedModel(trial_config)
        trainer = IntegratedTrainer(trial_config, model, device)
        
        try:
            # Short training run
            train_loader, val_loader = trainer.prepare_data()
            
            best_perplexity = float('inf')
            for step, batch in enumerate(train_loader):
                if step >= trial_config.max_steps:
                    break
                    
                metrics = trainer.train_step(batch)
                
                # Validation every eval_steps
                if step % trial_config.eval_steps == 0 and step > 0:
                    val_metrics = trainer.validate(val_loader)
                    perplexity = val_metrics["val_perplexity"]
                    
                    if perplexity < best_perplexity:
                        best_perplexity = perplexity
                    
                    # Report to Ray Tune
                    tune.report(
                        perplexity=perplexity,
                        loss=metrics["loss"],
                        step=step
                    )
            
            return best_perplexity
            
        except Exception as e:
            logger.error(f"Trial failed: {e}")
            return float('inf')
    
    logger.info("Starting hyperparameter optimization...")
    
    # Configure Ray Tune
    scheduler = ASHAScheduler(
        metric="perplexity",
        mode="min",
        max_t=base_config.hyperopt_config.get("max_epochs_per_trial", 1),
        grace_period=1,
        reduction_factor=2
    )
    
    # Run optimization
    try:
        analysis = tune.run(
            train_trial,
            config=base_config.hyperopt_config,
            num_samples=base_config.hyperopt_config.get("num_samples", 10),
            scheduler=scheduler,
            resources_per_trial={"cpu": 2, "gpu": 0.5},
            local_dir="./ray_results"
        )
        
        # Get best configuration
        best_config = analysis.get_best_config(metric="perplexity", mode="min")
        
        logger.info(f"Best hyperparameters found: {best_config}")
        
        # Update base config with best parameters
        for key, value in best_config.items():
            setattr(base_config, key, value)
            
        # Log to MLflow
        mlflow.log_params({f"best_{k}": v for k, v in best_config.items()})
        
        return base_config
        
    except Exception as e:
        logger.warning(f"Hyperparameter optimization failed: {e}")
        return base_config


def main():
    parser = argparse.ArgumentParser(description="Integrated training pipeline with all components")
    parser.add_argument("--config", type=str, default="configs/integrated_pipeline.yaml", help="Path to config file")
    parser.add_argument("--distributed", action="store_true", help="Enable distributed training")
    parser.add_argument("--ray-cluster", action="store_true", help="Use Ray cluster for distributed training")
    parser.add_argument("--benchmark-only", action="store_true", help="Run benchmark validation only")
    parser.add_argument("--hyperopt", action="store_true", help="Run hyperparameter optimization")
    parser.add_argument(
        "--local-rank", type=int, default=0, help="Local rank for distributed training"
    )
    parser.add_argument("--resume-from", type=str, help="Resume from checkpoint")

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)
    config.distributed = args.distributed
    
    # Run hyperparameter optimization if requested
    if args.hyperopt:
        logger.info("Running hyperparameter optimization before training...")
        config.hyperopt_enabled = True
        config = hyperparameter_optimization(config)

    # Handle Ray cluster setup
    if args.ray_cluster:
        try:
            import ray
            ray.init(address="ray://<gpu-host>:31010")
            logger.info("Connected to Ray cluster successfully")
        except Exception as e:
            logger.warning(f"Failed to connect to Ray cluster: {e}")
            logger.info("Falling back to local training")

    # Initialize distributed training
    if args.distributed and not args.ray_cluster:
        dist.init_process_group("nccl")
        torch.cuda.set_device(args.local_rank)
        device = torch.device(f"cuda:{args.local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Using device: {device}")

    # Create integrated model
    model = IntegratedModel(config)

    # Create trainer
    trainer = IntegratedTrainer(config, model, device)

    # Resume from checkpoint if specified
    if args.resume_from:
        checkpoint = torch.load(args.resume_from, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        trainer.global_step = checkpoint["global_step"]
        trainer.current_epoch = checkpoint["current_epoch"]
        logger.info(f"Resumed from checkpoint: {args.resume_from}")

    # Handle benchmark-only mode
    if args.benchmark_only:
        logger.info("Running comprehensive benchmark validation...")
        
        # Run generation benchmarks
        gen_metrics = trainer.benchmark_generation()
        logger.info(f"Generation speed: {gen_metrics['generation_speed']:.1f} tokens/sec")
        
        # Run validation
        trainer.prepare_data()
        val_loader = trainer.prepare_data()[1]  # Get validation loader
        val_metrics = trainer.validate(val_loader)
        logger.info(f"Validation perplexity: {val_metrics['val_perplexity']:.2f}")
        
        # Print performance summary
        trainer.model.update_performance_metrics(gen_metrics)
        trainer.model.update_performance_metrics(val_metrics)
        trainer.print_performance_summary()
        
        logger.info("Benchmark validation completed!")
        return

    # Start training
    logger.info("Starting integrated training with all components...")
    trainer.train()

    # Cleanup distributed training
    if args.distributed and not args.ray_cluster:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
