#!/usr/bin/env python3
"""
Parallel Experiments Training Script
====================================

Run independent experiments on different GPUs simultaneously.
Each GPU runs its own complete training with different hyperparameters.

Key Benefits:
- No GPU communication overhead
- Full GPU utilization (each runs at 100%)
- Easy hyperparameter exploration
- Natural fault tolerance

Usage:
    # Run on specific GPU
    CUDA_VISIBLE_DEVICES=0 python train_parallel_experiments.py --config=exp1.yaml --gpu=0
    
    # Or use the launcher
    python train_parallel_experiments.py --launch-parallel
"""

import os
import sys
import time
import logging
import json
import subprocess
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import yaml
import torch
import multiprocessing as mp

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import main as train_main

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment."""
    
    name: str
    gpu_id: int
    base_config: str
    overrides: Dict[str, Any]
    
    def to_env_vars(self) -> Dict[str, str]:
        """Convert to environment variables."""
        env = {
            'CUDA_VISIBLE_DEVICES': str(self.gpu_id),
            'EXPERIMENT_NAME': self.name,
            'GPU_ID': str(self.gpu_id),
        }
        
        # Add overrides as env vars
        if 'perplexity_threshold' in self.overrides:
            env['PERPLEXITY_THRESHOLD'] = str(self.overrides['perplexity_threshold'])
        if 'learning_rate' in self.overrides:
            env['LEARNING_RATE'] = str(self.overrides['learning_rate'])
        if 'pma_enabled' in self.overrides:
            env['PMA_ENABLED'] = str(self.overrides['pma_enabled']).lower()
        
        return env


class ParallelExperimentLauncher:
    """Launch and manage parallel experiments on different GPUs."""
    
    def __init__(self, experiment_suite: str = "default"):
        self.experiment_suite = experiment_suite
        self.experiments = self._load_experiment_suite()
        
    def _load_experiment_suite(self) -> List[ExperimentConfig]:
        """Load experiment configurations."""
        
        # Default experiment suite
        if self.experiment_suite == "default":
            return [
                ExperimentConfig(
                    name="stage1_threshold_15",
                    gpu_id=0,
                    base_config="configs/staged_training_dev.yaml",
                    overrides={
                        'perplexity_threshold': 15.0,
                        'experiment_suffix': 'thresh15',
                    }
                ),
                ExperimentConfig(
                    name="stage1_threshold_20",
                    gpu_id=1,
                    base_config="configs/staged_training_dev.yaml",
                    overrides={
                        'perplexity_threshold': 20.0,
                        'experiment_suffix': 'thresh20',
                    }
                ),
            ]
        
        # ByteDance PMA comparison suite
        elif self.experiment_suite == "pma_comparison":
            return [
                ExperimentConfig(
                    name="with_pma",
                    gpu_id=0,
                    base_config="configs/example_with_pma.yaml",
                    overrides={
                        'pma_enabled': True,
                        'experiment_suffix': 'pma_on',
                    }
                ),
                ExperimentConfig(
                    name="without_pma",
                    gpu_id=1,
                    base_config="configs/example_with_pma.yaml",
                    overrides={
                        'pma_enabled': False,
                        'experiment_suffix': 'pma_off',
                    }
                ),
            ]
        
        # Learning rate exploration
        elif self.experiment_suite == "lr_exploration":
            return [
                ExperimentConfig(
                    name=f"lr_{lr}",
                    gpu_id=i,
                    base_config="configs/staged_training_dev.yaml",
                    overrides={
                        'learning_rate': lr,
                        'experiment_suffix': f'lr{lr}',
                    }
                )
                for i, lr in enumerate([1e-4, 5e-4, 1e-3, 5e-3])
                if i < torch.cuda.device_count()
            ]
        
        # Load from file
        else:
            suite_path = Path(f"experiments/{self.experiment_suite}.yaml")
            if suite_path.exists():
                with open(suite_path) as f:
                    suite_data = yaml.safe_load(f)
                return [
                    ExperimentConfig(**exp_data)
                    for exp_data in suite_data['experiments']
                ]
            else:
                raise ValueError(f"Unknown experiment suite: {self.experiment_suite}")
    
    def launch_experiment(self, experiment: ExperimentConfig) -> subprocess.Popen:
        """Launch a single experiment as a subprocess."""
        
        # Build command
        cmd = [
            sys.executable,
            "train.py",
            "--mode=local",
            f"--config={experiment.base_config}",
        ]
        
        # Add overrides
        for key, value in experiment.overrides.items():
            if key != 'experiment_suffix':
                cmd.append(f"--{key}={value}")
        
        # Set up environment
        env = os.environ.copy()
        env.update(experiment.to_env_vars())
        
        # Add MLflow run name
        env['MLFLOW_RUN_NAME'] = f"{experiment.name}_gpu{experiment.gpu_id}"
        
        # Launch process
        logger.info(f"🚀 Launching {experiment.name} on GPU {experiment.gpu_id}")
        logger.info(f"   Command: {' '.join(cmd)}")
        logger.info(f"   Overrides: {experiment.overrides}")
        
        process = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
        )
        
        return process
    
    def monitor_experiments(self, processes: Dict[str, subprocess.Popen]):
        """Monitor running experiments and display status."""
        
        logger.info("\n📊 Monitoring experiments...")
        logger.info("=" * 80)
        
        # Create log files
        log_dir = Path("logs/parallel_experiments")
        log_dir.mkdir(parents=True, exist_ok=True)
        
        log_files = {}
        for name in processes:
            log_path = log_dir / f"{name}_{int(time.time())}.log"
            log_files[name] = open(log_path, 'w')
            logger.info(f"📝 Logging {name} to {log_path}")
        
        # Monitor loop
        try:
            while processes:
                time.sleep(5)  # Check every 5 seconds
                
                completed = []
                for name, process in processes.items():
                    # Check if process is still running
                    if process.poll() is not None:
                        completed.append(name)
                        logger.info(f"✅ {name} completed with code {process.returncode}")
                    else:
                        # Read and log output
                        try:
                            line = process.stdout.readline()
                            if line:
                                log_files[name].write(line)
                                log_files[name].flush()
                                
                                # Show important lines
                                if any(keyword in line.lower() for keyword in ['loss=', 'perplexity=', 'error', 'warning']):
                                    logger.info(f"[{name}] {line.strip()}")
                        except:
                            pass
                
                # Remove completed processes
                for name in completed:
                    del processes[name]
                    log_files[name].close()
                
                if processes:
                    logger.info(f"\n⏳ Running: {list(processes.keys())}")
        
        finally:
            # Clean up
            for f in log_files.values():
                if not f.closed:
                    f.close()
    
    def launch_all(self):
        """Launch all experiments in parallel."""
        
        logger.info(f"\n🎯 Launching experiment suite: {self.experiment_suite}")
        logger.info(f"📊 Total experiments: {len(self.experiments)}")
        logger.info(f"🖥️  Available GPUs: {torch.cuda.device_count()}")
        logger.info("=" * 80)
        
        # Check GPU availability
        if not torch.cuda.is_available():
            logger.error("❌ No GPUs available!")
            return
        
        available_gpus = torch.cuda.device_count()
        if len(self.experiments) > available_gpus:
            logger.warning(
                f"⚠️  More experiments ({len(self.experiments)}) than GPUs ({available_gpus}). "
                f"Only first {available_gpus} will run."
            )
            self.experiments = self.experiments[:available_gpus]
        
        # Launch experiments
        processes = {}
        for experiment in self.experiments:
            if experiment.gpu_id < available_gpus:
                process = self.launch_experiment(experiment)
                processes[experiment.name] = process
                time.sleep(2)  # Stagger launches
        
        # Monitor until completion
        self.monitor_experiments(processes)
        
        logger.info("\n✅ All experiments completed!")
        logger.info(f"📁 Logs saved to: logs/parallel_experiments/")


def create_experiment_suite_file():
    """Create an example experiment suite file."""
    
    example_suite = {
        'name': 'bytedance_pma_grid',
        'description': 'Grid search for ByteDance PMA hyperparameters',
        'experiments': [
            {
                'name': 'pma_ema_9999',
                'gpu_id': 0,
                'base_config': 'configs/example_with_pma.yaml',
                'overrides': {
                    'pma_ema_decay': 0.9999,
                    'experiment_suffix': 'ema9999',
                }
            },
            {
                'name': 'pma_ema_999',
                'gpu_id': 1,
                'base_config': 'configs/example_with_pma.yaml',
                'overrides': {
                    'pma_ema_decay': 0.999,
                    'experiment_suffix': 'ema999',
                }
            },
            {
                'name': 'pma_ema_99',
                'gpu_id': 2,
                'base_config': 'configs/example_with_pma.yaml',
                'overrides': {
                    'pma_ema_decay': 0.99,
                    'experiment_suffix': 'ema99',
                }
            },
            {
                'name': 'pma_checkpoint_50',
                'gpu_id': 3,
                'base_config': 'configs/example_with_pma.yaml',
                'overrides': {
                    'pma_checkpoint_interval': 50,
                    'experiment_suffix': 'ckpt50',
                }
            },
        ]
    }
    
    # Save example
    os.makedirs('experiments', exist_ok=True)
    with open('experiments/bytedance_pma_grid.yaml', 'w') as f:
        yaml.dump(example_suite, f, default_flow_style=False)
    
    logger.info("📝 Created example experiment suite: experiments/bytedance_pma_grid.yaml")


def main():
    """Main entry point."""
    
    parser = argparse.ArgumentParser(description="Parallel Experiments Launcher")
    parser.add_argument(
        '--launch-parallel',
        action='store_true',
        help='Launch parallel experiments'
    )
    parser.add_argument(
        '--suite',
        default='default',
        help='Experiment suite to run (default, pma_comparison, lr_exploration, or custom file)'
    )
    parser.add_argument(
        '--create-example',
        action='store_true',
        help='Create an example experiment suite file'
    )
    
    # Single experiment mode
    parser.add_argument('--config', help='Config file for single experiment')
    parser.add_argument('--gpu', type=int, default=0, help='GPU to use')
    
    args = parser.parse_args()
    
    if args.create_example:
        create_experiment_suite_file()
    elif args.launch_parallel:
        # Launch parallel experiments
        launcher = ParallelExperimentLauncher(args.suite)
        launcher.launch_all()
    else:
        # Single experiment mode
        if not args.config:
            parser.error("Either --launch-parallel or --config must be specified")
        
        # Set GPU
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        
        # Run training
        logger.info(f"🚀 Running single experiment on GPU {args.gpu}")
        train_main()


if __name__ == "__main__":
    main()