"""
Distributed Training Infrastructure Setup for SEDD + SmolLM3 Pipeline

This module sets up a distributed training pipeline that:
1. Uses your laptop as the coordination node
2. Leverages your workstation for heavy compute (2 GPUs)
3. Stores large datasets on your NAS
4. Implements SmolLM3-style data processing and training

Hardware Architecture:
- Laptop (Mac M2): Coordination, monitoring, light preprocessing
- Workstation (Linux 2xGPU): Main training compute
- NAS: Dataset storage (multi-TB capacity)

Training Configuration:
- 11.2T tokens following SmolLM3 methodology
- Distributed data loading from NAS
- Ray-based coordination and fault tolerance
- SEDD model with SmolLM3 architectural improvements
"""

import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import ray
import torch
import yaml
from ray import tune
from ray.train import ScalingConfig
from ray.train.torch import TorchTrainer

from .config import InfrastructureConfig, load_config, validate_environment

logger = logging.getLogger(__name__)


@dataclass
class SmolLMDatasetConfig:
    """Configuration for SmolLM3-style datasets."""

    # Dataset sources with HuggingFace paths
    datasets: Dict[str, Dict] = None

    def __post_init__(self):
        if self.datasets is None:
            self.datasets = {
                "web": {
                    "sources": [
                        "HuggingFaceFW/fineweb-edu",  # High-quality web data
                        "allenai/dolma",  # Diverse web content
                        "togethercomputer/RedPajama-Data-1T",  # Web subset
                    ],
                    "preprocessing": {
                        "min_length": 100,
                        "max_length": 8192,
                        "language_filter": ["en", "es", "fr", "de"],  # Multilingual
                        "deduplication": True,
                        "quality_filter": True,
                    },
                },
                "code": {
                    "sources": [
                        "bigcode/the-stack-v2",  # Code dataset
                        "HuggingFaceFW/fineweb-edu",  # Code-related web content
                        "codeparrot/github-code",  # GitHub repositories
                    ],
                    "preprocessing": {
                        "languages": ["python", "javascript", "java", "cpp", "go", "rust"],
                        "min_stars": 1,
                        "max_file_size": 50_000,
                        "license_filter": ["mit", "apache-2.0", "bsd-3-clause"],
                    },
                },
                "math": {
                    "sources": [
                        "microsoft/orca-math-word-problems-200k",
                        "hendrycks/competition_math",
                        "openai/gsm8k",
                        "AI-MO/NuminaMath-CoT",  # Mathematical reasoning
                    ],
                    "preprocessing": {
                        "format": "question_answer",
                        "include_reasoning": True,
                        "difficulty_levels": ["elementary", "middle", "high", "college"],
                    },
                },
            }


class DistributedTrainingCoordinator:
    """Coordinates distributed training across laptop, workstation, and NAS."""

    def __init__(self, config: InfrastructureConfig):
        self.config = config
        self.ray_initialized = False

    def setup_infrastructure(self):
        """Set up the complete distributed training infrastructure."""
        logger.info("Setting up distributed training infrastructure...")

        # 1. Verify network connectivity
        self._verify_connectivity()

        # 2. Set up NAS mounting on workstation
        self._setup_nas_mounting()

        # 3. Initialize Ray cluster
        self._setup_ray_cluster()

        # 4. Set up dataset pipeline
        self._setup_dataset_pipeline()

        # 5. Configure monitoring
        self._setup_monitoring()

        logger.info("Infrastructure setup complete!")

    def _verify_connectivity(self):
        """Verify network connectivity between all nodes."""

        nodes = {"workstation": self.config.workstation_hostname, "nas": self.config.nas_ip}

        for name, target in nodes.items():
            try:
                if name == "workstation":
                    # Test SSH connectivity to workstation
                    result = subprocess.run(
                        self.config.get_ssh_command_base() + ["echo", "SSH connection test"],
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    if result.returncode == 0:
                        logger.info(f"✓ {name} ({target}) is reachable via SSH")
                    else:
                        logger.error(f"✗ {name} ({target}) SSH failed: {result.stderr}")
                        raise ConnectionError(f"Cannot SSH to {name}")
                else:
                    # Test network connectivity to NAS
                    result = subprocess.run(
                        ["ping", "-c", "1", "-W", "3000", target],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    if result.returncode == 0:
                        logger.info(f"✓ {name} ({target}) is reachable")
                    else:
                        logger.error(f"✗ {name} ({target}) is not reachable")
                        raise ConnectionError(f"Cannot reach {name}")
            except subprocess.TimeoutExpired:
                logger.error(f"✗ {name} ({target}) connection timeout")
                raise ConnectionError(f"Timeout reaching {name}")

    def _setup_nas_mounting(self):
        """Set up NAS mounting on workstation."""
        mount_script = f"""#!/bin/bash
# NAS mounting script for workstation
# Generated automatically from .env configuration

set -e

echo "Setting up NAS mounting..."

# Create mount point
sudo mkdir -p {self.config.nas_mount_path}

# Mount NAS using configuration from .env
echo "Mounting {self.config.nas_type.upper()} share..."
{self.config.get_nas_mount_command()}

# Create directory structure
mkdir -p {self.config.datasets_base_path}
mkdir -p {self.config.checkpoints_path}
mkdir -p {self.config.logs_path}

# Set permissions
sudo chown -R {self.config.ssh_user}:{self.config.ssh_user} {self.config.nas_mount_path}

echo "✅ NAS mounted successfully at {self.config.nas_mount_path}"
echo "📁 Datasets: {self.config.datasets_base_path}"
echo "💾 Checkpoints: {self.config.checkpoints_path}"
echo "📝 Logs: {self.config.logs_path}"
"""

        # Save mount script
        mount_script_path = Path("infrastructure/mount_nas.sh")
        mount_script_path.parent.mkdir(exist_ok=True)
        mount_script_path.write_text(mount_script)
        mount_script_path.chmod(0o755)

        logger.info(f"NAS mount script created: {mount_script_path}")
        logger.info(f"Run this on your workstation: bash {mount_script_path}")

    def _setup_ray_cluster(self):
        """Set up Ray cluster with laptop as head node."""

        # Ray head node configuration (laptop)
        head_config = {
            "cluster_name": "sedd-training-cluster",
            "port": self.config.ray_head_port,
            "dashboard_port": self.config.ray_dashboard_port,
            "object_store_memory": self.config.ray_object_store_memory,
            "resources": {"coordinator": 1, "laptop_cpu": 8},
        }

        # Ray worker configuration (workstation)
        worker_config = {
            "address": self.config.get_workstation_connection_string(),
            "resources": {
                "trainer": 1,
                "GPU": self.config.num_gpus_workstation,
                "workstation_cpu": 16,
            },
        }

        # Create Ray cluster configuration files
        cluster_yaml = {
            "cluster_name": "sedd-training",
            "head_node": {"node_config": head_config},
            "worker_nodes": [{"node_config": worker_config, "min_workers": 1, "max_workers": 1}],
        }

        cluster_config_path = Path("infrastructure/ray_cluster.yaml")
        cluster_config_path.parent.mkdir(exist_ok=True)
        with open(cluster_config_path, "w") as f:
            yaml.dump(cluster_yaml, f, default_flow_style=False)

        # Ray startup scripts
        head_start_script = f"""#!/bin/bash
# Start Ray head node on laptop
ray start --head \\
    --port={self.config.ray_head_port} \\
    --dashboard-port={self.config.ray_dashboard_port} \\
    --object-store-memory={self.config.ray_object_store_memory} \\
    --resources='{{"coordinator": 1, "laptop_cpu": 8}}' \\
    --verbose

echo "Ray head node started. Dashboard: http://localhost:{self.config.ray_dashboard_port}"
echo "Worker connect command:"
echo "ray start --address='{self.config.laptop_ip}:{self.config.ray_head_port}' --resources='{{"trainer": 1, "GPU": {self.config.num_gpus_workstation}, "workstation_cpu": 16}}'"
"""

        worker_start_script = f"""#!/bin/bash
# Start Ray worker on workstation
# Run this script on {self.config.workstation_hostname}

ray start --address='{self.config.get_workstation_connection_string()}' \\
    --resources='{{"trainer": 1, "GPU": {self.config.num_gpus_workstation}, "workstation_cpu": 16}}' \\
    --verbose

echo "✅ Ray worker connected to {self.config.get_workstation_connection_string()}"
echo "📊 Available resources: {self.config.num_gpus_workstation} GPUs, 16 CPUs"
"""

        # Save startup scripts
        head_script_path = Path("infrastructure/start_ray_head.sh")
        worker_script_path = Path("infrastructure/start_ray_worker.sh")

        head_script_path.write_text(head_start_script)
        worker_script_path.write_text(worker_start_script)

        head_script_path.chmod(0o755)
        worker_script_path.chmod(0o755)

        logger.info(f"Ray cluster configuration saved to {cluster_config_path}")
        logger.info(f"Start head node: bash {head_script_path}")
        logger.info(f"Start worker node: bash {worker_script_path}")

    def _setup_dataset_pipeline(self):
        """Set up dataset downloading and preprocessing pipeline."""

        dataset_pipeline_script = f"""#!/usr/bin/env python3
'''
Dataset Pipeline for SEDD Training with SmolLM3 Data

This script:
1. Downloads datasets to NAS storage
2. Preprocesses data according to SmolLM3 methodology
3. Creates streaming dataloaders for distributed training
4. Implements local caching for performance
'''

import os
import sys
from pathlib import Path
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer
import ray

# Dataset configuration
DATASETS_BASE = "{self.config.datasets_base_path}"
CACHE_SIZE_GB = {self.config.local_cache_size_gb}

def download_and_process_datasets():
    \"\"\"Download and process all datasets.\"\"\"

    # Web datasets
    print("Downloading web datasets...")
    web_datasets = []

    # FineWeb-Edu (high-quality web data)
    try:
        fineweb = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="default",
            split="train",
            streaming=True,
            cache_dir=f"{{DATASETS_BASE}}/cache"
        )
        web_datasets.append(fineweb)
        print("✓ FineWeb-Edu loaded")
    except Exception as e:
        print(f"✗ FineWeb-Edu failed: {{e}}")

    # Code datasets
    print("Downloading code datasets...")
    code_datasets = []

    try:
        the_stack = load_dataset(
            "bigcode/the-stack-v2",
            data_dir="data",
            split="train",
            streaming=True,
            cache_dir=f"{{DATASETS_BASE}}/cache"
        )
        code_datasets.append(the_stack)
        print("✓ The Stack v2 loaded")
    except Exception as e:
        print(f"✗ The Stack v2 failed: {{e}}")

    # Math datasets
    print("Downloading math datasets...")
    math_datasets = []

    try:
        orca_math = load_dataset(
            "microsoft/orca-math-word-problems-200k",
            split="train",
            cache_dir=f"{{DATASETS_BASE}}/cache"
        )
        math_datasets.append(orca_math)
        print("✓ Orca Math loaded")
    except Exception as e:
        print(f"✗ Orca Math failed: {{e}}")

    return web_datasets, code_datasets, math_datasets

def create_training_mixture(web_ds, code_ds, math_ds, composition):
    \"\"\"Create training mixture according to SmolLM3 composition.\"\"\"

    # Calculate dataset sizes based on composition
    total_tokens = {self.config.max_tokens}
    web_tokens = int(total_tokens * composition['web'])
    code_tokens = int(total_tokens * composition['code'])
    math_tokens = int(total_tokens * composition['math'])

    print(f"Training mixture:")
    print(f"  Web: {{web_tokens:,}} tokens ({{composition['web']:.1%}})")
    print(f"  Code: {{code_tokens:,}} tokens ({{composition['code']:.1%}})")
    print(f"  Math: {{math_tokens:,}} tokens ({{composition['math']:.1%}})")

    # TODO: Implement actual dataset mixing and sampling
    # This would involve:
    # 1. Tokenizing all datasets
    # 2. Creating weighted sampling
    # 3. Shuffling and chunking
    # 4. Saving processed datasets to NAS

    return "training_mixture_ready"

if __name__ == "__main__":
    print("Starting dataset pipeline...")

    # Download datasets
    web_ds, code_ds, math_ds = download_and_process_datasets()

    # Create training mixture
    composition = {{"web": 0.85, "code": 0.12, "math": 0.03}}
    mixture = create_training_mixture(web_ds, code_ds, math_ds, composition)

    print("Dataset pipeline complete!")
"""

        pipeline_script_path = Path("infrastructure/dataset_pipeline.py")
        pipeline_script_path.write_text(dataset_pipeline_script)
        pipeline_script_path.chmod(0o755)

        logger.info(f"Dataset pipeline script created: {pipeline_script_path}")

    def _setup_monitoring(self):
        """Set up monitoring and logging infrastructure."""

        monitoring_script = f"""#!/usr/bin/env python3
'''
Training Monitoring Dashboard

Monitors:
- Training progress and loss curves
- GPU utilization on workstation
- Network I/O between nodes
- Dataset streaming performance
- Checkpoint status
'''

import time
import psutil
import ray
from ray import train
import wandb
from pathlib import Path

class TrainingMonitor:
    def __init__(self):
        self.logs_path = Path("{self.config.logs_path}")
        self.logs_path.mkdir(exist_ok=True)

        # Initialize Weights & Biases
        wandb.init(
            project="sedd-smollm-training",
            config={{
                "architecture": "SEDD",
                "dataset": "SmolLM3-style",
                "hardware": "Mac M2 + Linux 2xGPU + NAS"
            }}
        )

    def monitor_training(self):
        \"\"\"Main monitoring loop.\"\"\"
        while True:
            try:
                # Get Ray cluster status
                cluster_status = ray.cluster_resources()

                # Get GPU utilization (if running on workstation)
                if torch.cuda.is_available():
                    gpu_stats = {{
                        f"gpu_{{i}}_util": torch.cuda.utilization(i)
                        for i in range(torch.cuda.device_count())
                    }}
                else:
                    gpu_stats = {{}}

                # Get system metrics
                system_stats = {{
                    "cpu_percent": psutil.cpu_percent(),
                    "memory_percent": psutil.virtual_memory().percent,
                    "disk_usage": psutil.disk_usage('/').percent
                }}

                # Log to wandb
                wandb.log({{
                    **cluster_status,
                    **gpu_stats,
                    **system_stats,
                    "timestamp": time.time()
                }})

                # Log to file
                with open(self.logs_path / "system_metrics.log", "a") as f:
                    f.write(f"{{time.time()}}: {{cluster_status}}\\n")

                time.sleep(30)  # Monitor every 30 seconds

            except Exception as e:
                print(f"Monitoring error: {{e}}")
                time.sleep(60)

if __name__ == "__main__":
    monitor = TrainingMonitor()
    monitor.monitor_training()
"""

        monitoring_script_path = Path("infrastructure/training_monitor.py")
        monitoring_script_path.write_text(monitoring_script)
        monitoring_script_path.chmod(0o755)

        logger.info(f"Monitoring script created: {monitoring_script_path}")


class SEDDDistributedTrainer:
    """Distributed trainer for SEDD models with SmolLM3 data."""

    def __init__(self, config: InfrastructureConfig):
        self.config = config

    def create_training_config(self):
        """Create Ray Train configuration for distributed SEDD training."""

        from src.models.sedd_model import SEDDConfig

        # SEDD model configuration with SmolLM3 improvements
        model_config = SEDDConfig(
            vocab_size=32000,  # Standard tokenizer size
            hidden_size=1024,  # Scaled for available GPUs
            num_layers=16,
            num_heads=16,
            intermediate_size=4096,
            # SmolLM3 architectural improvements
            num_kv_heads=4,  # Grouped Query Attention
            rope_theta=10000.0,
            use_rope=True,
            # SEDD-specific settings
            graph_type="absorb",  # Good for code generation
            loss_type="score_entropy",
            num_sampling_steps=32,
            # Training settings
            max_position_embeddings=self.config.sequence_length,
            dropout=0.1,
        )

        # Ray scaling configuration
        scaling_config = ScalingConfig(
            num_workers=1,  # One worker (workstation)
            use_gpu=True,
            resources_per_worker={"CPU": 8, "GPU": self.config.num_gpus_workstation},
        )

        # Training function
        def train_func(config):
            import torch
            from ray import train
            from torch.utils.data import DataLoader

            from src.models.sedd_model import create_sedd_model

            # Create model
            model = create_sedd_model(model_config)
            model = torch.nn.DataParallel(model)  # Multi-GPU

            # Create optimizer (SmolLM3 settings)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=2e-4, betas=(0.9, 0.95), weight_decay=0.1, eps=1e-8
            )

            # Training loop
            for epoch in range(10):  # Start small
                for step, batch in enumerate(train_dataloader):
                    # Forward pass
                    outputs = model(batch["input_ids"], return_dict=True)
                    loss = outputs["loss"]

                    # Backward pass
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                    # Report metrics
                    train.report(
                        {
                            "loss": loss.item(),
                            "epoch": epoch,
                            "step": step,
                            "learning_rate": optimizer.param_groups[0]["lr"],
                        }
                    )

        return TorchTrainer(
            train_loop_per_worker=train_func,
            scaling_config=scaling_config,
            datasets={"train": "placeholder"},  # Will be replaced with actual data
        )


def create_deployment_scripts():
    """Create all deployment scripts for easy setup."""

    scripts_dir = Path("infrastructure/scripts")
    scripts_dir.mkdir(exist_ok=True)

    # Complete setup script
    setup_script = """#!/bin/bash
# Complete Infrastructure Setup Script

set -e

echo "🚀 Setting up SEDD + SmolLM3 distributed training infrastructure..."

# 1. Setup NAS mounting (run on workstation)
echo "Step 1: Setting up NAS mounting..."
if [ "$HOSTNAME" != "workstation" ]; then
    echo "Please run this on the workstation:"
    echo "bash infrastructure/mount_nas.sh"
    exit 1
fi

# 2. Install dependencies
echo "Step 2: Installing dependencies..."
pip install -r requirements.txt
pip install ray[train] wandb datasets transformers torch

# 3. Download initial datasets
echo "Step 3: Starting dataset download..."
python infrastructure/dataset_pipeline.py &

# 4. Start Ray cluster
echo "Step 4: Starting Ray cluster..."
echo "On laptop, run: bash infrastructure/start_ray_head.sh"
echo "On workstation, run: bash infrastructure/start_ray_worker.sh"

# 5. Start monitoring
echo "Step 5: Starting monitoring..."
python infrastructure/training_monitor.py &

echo "✅ Infrastructure setup complete!"
echo "Next steps:"
echo "1. Verify Ray cluster status: ray status"
echo "2. Start training: python train_distributed.py"
echo "3. Monitor progress: http://localhost:8265 (Ray dashboard)"
"""

    (scripts_dir / "setup_all.sh").write_text(setup_script)
    (scripts_dir / "setup_all.sh").chmod(0o755)

    logger.info(f"Deployment scripts created in {scripts_dir}")


def main():
    """Main setup function."""

    print("🚀 Setting up SEDD + SmolLM3 Distributed Training Infrastructure")
    print("=" * 70)

    try:
        # Validate environment first
        validate_environment()

        # Load configuration from .env
        config = load_config()

        from .config import print_config_summary

        print_config_summary(config)

        # Set up infrastructure
        coordinator = DistributedTrainingCoordinator(config)
        coordinator.setup_infrastructure()

        # Create deployment scripts
        create_deployment_scripts()

        print("\\n" + "=" * 70)
        print("✅ Infrastructure setup complete!")
        print("\\nNext steps:")
        print("1. Copy infrastructure/mount_nas.sh to your workstation and run it")
        print(f"2. SSH to workstation: ssh {config.ssh_user}@{config.workstation_hostname}")
        print("3. Start Ray head node on laptop: bash infrastructure/start_ray_head.sh")
        print("4. Start Ray worker on workstation: bash infrastructure/start_ray_worker.sh")
        print("5. Begin training: python train_distributed.py")

        print("\\n📊 Monitoring:")
        print(f"- Ray Dashboard: http://localhost:{config.ray_dashboard_port}")
        if config.wandb_api_key:
            print(f"- Weights & Biases: {config.wandb_project}")
        print(f"- System logs: {config.logs_path}")

    except Exception as e:
        print(f"❌ Setup failed: {e}")
        print("\\nPlease check your .env file configuration.")
        return 1

    return 0


if __name__ == "__main__":
    main()
