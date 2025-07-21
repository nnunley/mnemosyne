#!/usr/bin/env python3
"""
Ray Distributed Training with Proper Code Packaging.

Fixes module import issues by properly packaging the source code for Ray workers.
"""

import argparse
import logging
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict

import ray
import torch
import yaml
from jinja2 import Template
from ray import train
from ray.train import RunConfig, ScalingConfig
from ray.train.torch import TorchTrainer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_runtime_env():
    """Create a runtime environment with the project source code."""
    
    # Create a temporary directory for packaging
    temp_dir = Path(tempfile.mkdtemp())
    package_path = temp_dir / "diffusion_model.zip"
    
    # Project root directory
    project_root = Path(__file__).parent
    
    # Create zip package with source code
    with zipfile.ZipFile(package_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Add all Python files from src/
        src_dir = project_root / "src"
        if src_dir.exists():
            for py_file in src_dir.rglob("*.py"):
                arcname = py_file.relative_to(project_root)
                zipf.write(py_file, arcname)
                logger.info(f"Adding to package: {arcname}")
        
        # Add configuration files
        configs_dir = project_root / "configs"
        if configs_dir.exists():
            for config_file in configs_dir.rglob("*.yaml*"):
                arcname = config_file.relative_to(project_root)
                zipf.write(config_file, arcname)
                logger.info(f"Adding config: {arcname}")
        
        # Add main training script
        train_file = project_root / "train.py"
        if train_file.exists():
            zipf.write(train_file, "train.py")
            logger.info("Adding train.py")
            
        # Add __init__.py files to make packages work
        for init_file in project_root.rglob("__init__.py"):
            if "src" in str(init_file):
                arcname = init_file.relative_to(project_root)
                zipf.write(init_file, arcname)
                logger.info(f"Adding __init__.py: {arcname}")
    
    # Create runtime environment
    runtime_env = {
        "py_modules": [str(package_path)],
        "env_vars": {
            "PYTHONPATH": "/home/ray:/home/ray/diffusion_model",
            "RAY_DEDUP_LOGS": "0",  # Show all logs for debugging
        },
        "pip": [
            "torch>=2.0.0",
            "transformers>=4.30.0", 
            "datasets>=2.10.0",
            "mlflow>=2.5.0",
            "jinja2>=3.0.0",
            "pydantic>=2.0.0",
            "numpy>=1.20.0",
        ]
    }
    
    logger.info(f"✅ Runtime environment created with package: {package_path}")
    return runtime_env

def train_worker(config_dict: Dict[str, Any]):
    """Training function that runs on each Ray worker with proper imports."""
    
    # Setup worker logging
    import logging
    logging.basicConfig(level=logging.INFO)
    worker_logger = logging.getLogger(__name__)
    worker_logger.info("🔄 Ray worker starting...")
    
    try:
        # Ensure the working directory is correct
        import os
        import sys
        
        # Add current directory to Python path
        sys.path.insert(0, "/home/ray")
        sys.path.insert(0, "/home/ray/diffusion_model")
        
        worker_logger.info(f"Python path: {sys.path[:3]}")
        worker_logger.info(f"Current working directory: {os.getcwd()}")
        
        # Import after path setup
        from src.config.training_config import TrainingConfigComplete
        from src.training.strategies import RayStrategy
        from src.training.trainer import SEDDTrainer
        from src.training.staged_trainer import MultiStageTrainer
        
        worker_logger.info("✅ All imports successful")
        
        # Reconstruct config from dict
        config = TrainingConfigComplete(**config_dict)
        worker_logger.info(f"🎯 Training config loaded: {config.experiment.name}")
        
        # Check if this is a multi-stage training configuration
        has_training_stages = (hasattr(config, 'training_stages') and 
                              getattr(config, 'training_stages', None) is not None)
        is_smollm_schedule = 'smollm_schedule' in config.experiment.name.lower()
        
        if has_training_stages or is_smollm_schedule:
            worker_logger.info("📚 Multi-stage Ray training detected - using MultiStageTrainer")
            
            # Create multi-stage trainer
            trainer = MultiStageTrainer(
                config_path=config_dict.get('config_path', '/tmp/temp_config.yaml'),
                model_config=config
            )
            
            # Train all stages
            result = trainer.train_all_stages()
            
            # Merge final checkpoints if enabled
            if hasattr(config, 'model_merging') and config.model_merging.get('enabled', False):
                worker_logger.info("🔄 Merging final checkpoints...")
                trainer.merge_checkpoints(config.model_merging)
            
            worker_logger.info(f"✅ Multi-stage training complete: {result}")
            return result
        else:
            # Single-stage Ray training
            strategy = RayStrategy()
            trainer = SEDDTrainer(strategy, config)
            
            # Train the model
            result = trainer.train()
            
            worker_logger.info(f"✅ Ray training complete: {result}")
            return result
            
    except Exception as e:
        worker_logger.error(f"❌ Ray worker failed: {e}")
        import traceback
        worker_logger.error(f"Traceback: {traceback.format_exc()}")
        raise

def run_ray_training_with_packaging(config, num_workers=1, use_gpu=True):
    """Run Ray training with proper code packaging."""
    
    logger.info("🚀 Starting Ray distributed training with code packaging...")
    
    # Create runtime environment with source code
    runtime_env = create_runtime_env()
    
    # Initialize Ray if not already connected
    if not ray.is_initialized():
        # Connect to existing cluster or start local
        ray_address = os.environ.get("RAY_ADDRESS", "auto")
        logger.info(f"🔗 Connecting to Ray: {ray_address}")
        ray.init(address=ray_address)
    
    # Create trainer configuration
    trainer_config = {
        "train_loop_per_worker": train_worker,
        "train_loop_config": config.model_dump(),
        "scaling_config": ScalingConfig(
            num_workers=num_workers,
            use_gpu=use_gpu,
            resources_per_worker={"CPU": 8, "GPU": 1} if use_gpu else {"CPU": 8}
        ),
        "run_config": RunConfig(
            storage_path="/fast/checkpoints",
            name=config.experiment.name,
            checkpoint_config=train.CheckpointConfig(
                num_to_keep=3,
                checkpoint_score_attribute="training_step"
            )
        )
    }
    
    # Create trainer with runtime environment
    trainer = TorchTrainer(**trainer_config)
    
    logger.info("🎯 Starting Ray training...")
    
    try:
        # Submit training job with runtime environment
        result = trainer.fit()
        logger.info(f"✅ Ray training completed successfully: {result}")
        return result
        
    except Exception as e:
        logger.error(f"❌ Ray training failed: {e}")
        raise
    finally:
        # Cleanup
        logger.info("🔌 Shutting down Ray connection")
        ray.shutdown()

def main():
    """Main entry point for Ray distributed training."""
    parser = argparse.ArgumentParser(description="Ray Distributed Training with Packaging")
    parser.add_argument("--config", required=True, help="Configuration file path")
    parser.add_argument("--workers", type=int, default=1, help="Number of workers")
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU usage")
    parser.add_argument("--steps", type=int, help="Override max training steps")
    
    args = parser.parse_args()
    
    # Load and render configuration
    config_path = Path(args.config)
    
    # Handle Jinja2 templates
    if config_path.suffix == ".j2":
        logger.info(f"🎨 Configuration template detected: {config_path}")
        with open(config_path, 'r') as f:
            template_content = f.read()
        
        template = Template(template_content)
        rendered_content = template.render(
            # Add any template variables here
            environment="cluster",
            mode="ray"
        )
        
        # Save rendered config
        rendered_path = config_path.with_suffix('.yaml')
        with open(rendered_path, 'w') as f:
            f.write(rendered_content)
        
        config_path = rendered_path
        logger.info(f"✅ Rendered configuration saved to: {config_path}")
    
    # Load configuration
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Apply step override
    if args.steps:
        config_dict['training']['max_steps'] = args.steps
        logger.info(f"⚡ Override: max_steps = {args.steps}")
    
    # Validate and create config object
    from src.config.training_config import TrainingConfigComplete
    config = TrainingConfigComplete(**config_dict)
    
    logger.info("============================================================")
    logger.info("🚀 Ray Distributed Training with Code Packaging")
    logger.info(f"📊 Experiment: {config.experiment.name}")
    logger.info(f"🔧 Model: {config.model.name}")
    logger.info(f"📚 Dataset: {config.dataset.name}")
    logger.info(f"🎯 Training Steps: {config.training.max_steps}")
    logger.info(f"👥 Workers: {args.workers}")
    logger.info(f"🔥 GPU: {not args.no_gpu}")
    logger.info("============================================================")
    
    # Run Ray training
    result = run_ray_training_with_packaging(
        config=config,
        num_workers=args.workers,
        use_gpu=not args.no_gpu
    )
    
    logger.info(f"🎉 Training complete! Result: {result}")

if __name__ == "__main__":
    main()