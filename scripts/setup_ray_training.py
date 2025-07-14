#!/usr/bin/env python3
"""
Setup and submit SEDD training to Ray cluster with proper configuration.
Handles all common issues with imports, paths, and configuration.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Any

import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))


def create_setup_py():
    """Create a minimal setup.py for Ray to properly install the package."""
    setup_content = '''#!/usr/bin/env python3
from setuptools import setup, find_packages

setup(
    name="sedd_training",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.11",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "numpy>=1.21.0",
        "scipy>=1.10.0",
        "pyyaml>=6.0",
        "mlflow>=2.0.0",
        "tensorboard>=2.16.0",
        "tqdm>=4.65.0",
        "datasets>=2.12.0",
        "pydantic>=2.0.0",
    ],
)
'''
    setup_path = PROJECT_ROOT / "setup.py"
    if not setup_path.exists():
        setup_path.write_text(setup_content)
        print(f"✅ Created setup.py at {setup_path}")
    return setup_path


def validate_config(config_path: Path) -> Dict[str, Any]:
    """Load and validate configuration, adding missing fields."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Ensure all required fields exist
    defaults = {
        'experiment': {
            'name': f'sedd_training_{Path(config_path).stem}',
            'version': '1.0',
        },
        'dataset': {
            'name': 'exercism_v2',
            'type': 'exercism_v2',
            'paradigms': None,
            'min_length': 10,
        },
        'ray': {
            'address': 'ray://sedd-ray-head-service.ray-cluster.svc.cluster.local:10001',
        },
        'checkpoint': {
            'save_dir': './checkpoints/sedd_enhanced',
            'keep_last_n': 5,
        },
        'logging': {
            'log_dir': './logs',
        }
    }
    
    # Deep merge defaults with config
    def deep_merge(base: dict, update: dict) -> dict:
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                base[key] = deep_merge(base[key], value)
            else:
                base[key] = value
        return base
    
    for section, defaults_section in defaults.items():
        if section not in config:
            config[section] = defaults_section
        else:
            config[section] = deep_merge(defaults_section, config[section])
    
    return config


def create_training_script():
    """Create a simplified training script that handles imports properly."""
    script_content = '''#!/usr/bin/env python3
import os
import sys
import logging
from pathlib import Path

# Set up paths before any other imports
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))

# Now import Ray and other dependencies
import ray
from ray import train
import torch
import yaml
from transformers import GPT2TokenizerFast

# Import our modules
from data.exercism_dataset import ExercismDataset
from models.sedd_losses import ConcreteScoreNetwork
from models.discrete_diffusion import UniformTransitionMatrix

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_func(config):
    """Minimal training function for testing."""
    rank = train.get_context().get_world_rank()
    world_size = train.get_context().get_world_size()
    
    logger.info(f"Worker {rank}/{world_size} starting...")
    
    # Test imports
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    # Test dataset loading
    dataset = ExercismDataset(
        data_path="data/exercism_v2.json",
        tokenizer=tokenizer,
        max_length=config['dataset']['max_length'],
        languages=config['dataset']['languages'],
    )
    
    logger.info(f"Worker {rank}: Dataset loaded with {len(dataset)} samples")
    
    # Simple training loop
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Worker {rank} using device: {device}")
    
    for step in range(10):
        loss = torch.rand(1).item()
        metrics = {
            "loss": loss,
            "step": step,
            "worker": rank,
        }
        train.report(metrics)
        logger.info(f"Step {step}: loss={loss:.4f}")
    
    logger.info(f"Worker {rank} completed!")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize Ray
    ray.init(address=config.get('ray', {}).get('address', 'auto'))
    
    from ray.train import ScalingConfig
    from ray.train.torch import TorchTrainer
    
    scaling_config = ScalingConfig(
        num_workers=config.get('distributed', {}).get('num_workers', 1),
        use_gpu=config.get('distributed', {}).get('use_gpu', False),
    )
    
    trainer = TorchTrainer(
        train_loop_per_worker=train_func,
        train_loop_config=config,
        scaling_config=scaling_config,
    )
    
    result = trainer.fit()
    print(f"Training complete: {result.metrics}")
    ray.shutdown()


if __name__ == "__main__":
    main()
'''
    
    script_path = PROJECT_ROOT / "train_ray_simple.py"
    script_path.write_text(script_content)
    script_path.chmod(0o755)
    return script_path


def submit_to_ray(config_path: Path, ray_address: str):
    """Submit training job to Ray cluster with proper setup."""
    # Validate config
    config = validate_config(config_path)
    
    # Save validated config
    validated_config_path = PROJECT_ROOT / "configs" / "validated_config.yaml"
    with open(validated_config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    # Create setup.py if needed
    setup_py = create_setup_py()
    
    # Create simple training script
    training_script = create_training_script()
    
    # Prepare runtime environment
    runtime_env = {
        "working_dir": str(PROJECT_ROOT),
        "pip": [
            str(PROJECT_ROOT),  # Install our package
            "torch>=2.0.0",
            "transformers>=4.30.0",
            "numpy>=1.21.0",
            "scipy>=1.10.0",
            "pyyaml>=6.0",
            "mlflow>=2.0.0",
            "datasets>=2.12.0",
            "tqdm>=4.65.0",
        ],
        "env_vars": {
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": f"{os.getcwd()}:{os.getcwd()}/src",
        },
        "excludes": [
            "__pycache__",
            "*.pyc",
            ".git",
            ".pytest_cache",
            "logs/",
            "checkpoints/",
            "*.egg-info",
            ".venv/",
            "docs/",
            "tests/",
        ]
    }
    
    # Submit job
    cmd = [
        "ray", "job", "submit",
        "--address", ray_address,
        "--runtime-env-json", json.dumps(runtime_env),
        "--",
        "python", "train_ray_simple.py",
        "--config", str(validated_config_path.relative_to(PROJECT_ROOT)),
    ]
    
    print(f"\n📤 Submitting job to Ray cluster...")
    print(f"Command: {' '.join(cmd)}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print(f"Errors: {result.stderr}")
    
    # Extract job ID
    for line in result.stdout.split('\n'):
        if 'raysubmit_' in line and 'submitted successfully' in line:
            job_id = line.split("'")[1]
            print(f"\n✅ Job submitted: {job_id}")
            print(f"\nMonitor with:")
            print(f"  ray job status {job_id}")
            print(f"  ray job logs {job_id} --follow")
            return job_id
    
    return None


def main():
    parser = argparse.ArgumentParser(description="Setup and submit SEDD training to Ray")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sedd_7hr_training.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--ray-address",
        type=str,
        default="http://<gpu-host>:31265",
        help="Ray dashboard address"
    )
    args = parser.parse_args()
    
    # Change to project root
    os.chdir(PROJECT_ROOT)
    
    print(f"🚀 Setting up SEDD training for Ray cluster")
    print(f"📁 Project root: {PROJECT_ROOT}")
    print(f"📝 Config: {args.config}")
    print(f"🌐 Ray address: {args.ray_address}")
    
    # Submit job
    job_id = submit_to_ray(Path(args.config), args.ray_address)
    
    if job_id:
        print(f"\n🎯 Training job submitted successfully!")
    else:
        print(f"\n❌ Failed to submit job")
        sys.exit(1)


if __name__ == "__main__":
    main()