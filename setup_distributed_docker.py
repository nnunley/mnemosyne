#!/usr/bin/env python3
"""
Complete Docker-based SEDD + SmolLM3 Distributed Training Setup

This script orchestrates the deployment across:
- Laptop: Ray head node + coordination
- Workstation (<gpu-host>): Ray worker with 2 GPUs
- NAS (<nas-host>): MinIO S3 storage + data services

Usage:
    python setup_distributed_docker.py --setup     # Initial setup
    python setup_distributed_docker.py --start     # Start everything
    python setup_distributed_docker.py --train     # Begin training
    python setup_distributed_docker.py --status    # Check status
    python setup_distributed_docker.py --stop      # Stop everything
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from infrastructure.config import load_config, print_config_summary, validate_environment


class DistributedDockerManager:
    """Manages the complete distributed Docker training setup."""

    def __init__(self):
        try:
            validate_environment()
            self.config = load_config()
        except Exception as e:
            print(f"❌ Configuration error: {e}")
            sys.exit(1)

    def run_command(self, command: list, description: str, host: str = "local"):
        """Run a command locally or remotely."""
        try:
            if host == "local":
                print(f"🔧 {description} (local)...")
                result = subprocess.run(command, capture_output=True, text=True)
            else:
                # Run on remote host via SSH
                worker = self.config.worker_nodes[0] if host == "worker" else None
                if host == "worker" and worker:
                    ssh_cmd = self.config.get_ssh_command_base(worker) + [" ".join(command)]
                    print(f"🔧 {description} ({worker.hostname})...")
                    result = subprocess.run(ssh_cmd, capture_output=True, text=True)
                elif host == "nas":
                    nas_cmd = ["ssh", f"admin@{self.config.nas_hostname}"] + [" ".join(command)]
                    print(f"🔧 {description} ({self.config.nas_hostname})...")
                    result = subprocess.run(nas_cmd, capture_output=True, text=True)
                else:
                    print(f"❌ Unknown host: {host}")
                    return False

            if result.returncode == 0:
                print(f"✅ {description} completed")
                if result.stdout.strip():
                    print(f"   Output: {result.stdout.strip()}")
                return True
            else:
                print(f"❌ {description} failed")
                print(f"   Error: {result.stderr.strip()}")
                return False

        except Exception as e:
            print(f"❌ {description} failed with exception: {e}")
            return False

    def setup_infrastructure(self):
        """Set up the complete infrastructure."""
        print("🚀 Setting up distributed Docker training infrastructure...")
        print_config_summary(self.config)

        # 1. Build Docker image locally
        success = self.run_command(
            ["docker", "build", "-t", "sedd-training:latest", "."], "Building Docker image", "local"
        )
        if not success:
            return False

        # 2. Copy project to worker
        worker = self.config.worker_nodes[0]
        success = self.run_command(
            [
                "rsync",
                "-av",
                "--exclude='.git'",
                "--exclude='data'",
                str(project_root) + "/",
                f"{self.config.ssh_user}@{worker.hostname}:~/sedd-training/",
            ],
            f"Copying project to {worker.hostname}",
            "local",
        )
        if not success:
            print("⚠️  Project copy failed, worker might not have latest code")

        # 3. Build image on worker
        success = self.run_command(
            ["cd ~/sedd-training && docker build -t sedd-training:latest ."],
            "Building Docker image on worker",
            "worker",
        )
        if not success:
            print("⚠️  Worker image build failed")

        # 4. Copy project to NAS
        success = self.run_command(
            [
                "rsync",
                "-av",
                "--exclude='.git'",
                "--exclude='data'",
                str(project_root) + "/",
                f"admin@{self.config.nas_hostname}:/volume1/docker/sedd-training/",
            ],
            f"Copying project to {self.config.nas_hostname}",
            "local",
        )
        if not success:
            print("⚠️  NAS copy failed, data services might not work")

        print("✅ Infrastructure setup complete!")
        return True

    def start_services(self):
        """Start all distributed services."""
        print("🚀 Starting distributed training services...")

        # 1. Start MinIO on NAS
        print("📦 Starting S3 storage on NAS...")
        nas_success = self.run_command(
            [
                "cd /volume1/docker/sedd-training && docker-compose -f docker/docker-compose.storage.yml up -d"
            ],
            "Starting MinIO S3 storage",
            "nas",
        )

        if nas_success:
            # Setup MinIO buckets
            time.sleep(5)  # Wait for MinIO to start
            self.run_command(
                [
                    "cd /volume1/docker/sedd-training && docker-compose -f docker/docker-compose.storage.yml --profile setup up"
                ],
                "Setting up MinIO buckets",
                "nas",
            )

        # 2. Start Ray head node locally
        success = self.run_command(
            ["docker-compose", "up", "-d", "ray-head"], "Starting Ray head node", "local"
        )
        if not success:
            return False

        # Wait for head node to be ready
        print("⏳ Waiting for Ray head node to initialize...")
        time.sleep(10)

        # 3. Start Ray worker on workstation
        worker = self.config.worker_nodes[0]
        success = self.run_command(
            [
                "cd ~/sedd-training && docker-compose -f docker/docker-compose.workstation.yml up -d ray-worker"
            ],
            f"Starting Ray worker on {worker.hostname}",
            "worker",
        )
        if not success:
            print("⚠️  Worker failed to start, training will use local resources only")

        # 4. Verify cluster
        time.sleep(5)
        self.run_command(
            ["docker", "exec", "sedd-ray-head", "ray", "status"],
            "Checking Ray cluster status",
            "local",
        )

        print("✅ All services started!")
        print(f"📊 Ray Dashboard: http://localhost:{self.config.ray_dashboard_port}")
        print(f"🗄️  MinIO Console: http://{self.config.nas_hostname}:9001")
        print("🏋️  Ready for training!")

        return True

    def start_training(self, stage: int = 1):
        """Start the training process."""
        print(f"🏋️  Starting SEDD training - Stage {stage}...")

        # Start training with S3 data
        success = self.run_command(
            [
                "docker-compose",
                "--profile",
                "training",
                "up",
                "trainer",
                "--",
                "--stage",
                str(stage),
            ],
            f"Starting training for stage {stage}",
            "local",
        )

        if success:
            print("✅ Training started successfully!")
        else:
            print("❌ Training failed to start")

        return success

    def check_status(self):
        """Check the status of all services."""
        print("📊 Checking distributed training status...")

        # Check local services
        print("\n🖥️  Local Services:")
        self.run_command(["docker-compose", "ps"], "Local Docker services", "local")

        # Check Ray cluster
        print("\n🔗 Ray Cluster:")
        self.run_command(
            ["docker", "exec", "sedd-ray-head", "ray", "status"], "Ray cluster status", "local"
        )

        # Check worker
        worker = self.config.worker_nodes[0]
        print(f"\n⚙️  Worker ({worker.hostname}):")
        self.run_command(
            ["cd ~/sedd-training && docker-compose -f docker/docker-compose.workstation.yml ps"],
            "Worker services",
            "worker",
        )

        # Check NAS services
        print(f"\n🗄️  NAS ({self.config.nas_hostname}):")
        self.run_command(
            [
                "cd /volume1/docker/sedd-training && docker-compose -f docker/docker-compose.storage.yml ps"
            ],
            "NAS storage services",
            "nas",
        )

    def stop_services(self):
        """Stop all distributed services."""
        print("🛑 Stopping distributed training services...")

        # Stop training
        self.run_command(
            ["docker-compose", "--profile", "training", "down"], "Stopping training", "local"
        )

        # Stop local services
        self.run_command(["docker-compose", "down"], "Stopping local services", "local")

        # Stop worker
        worker = self.config.worker_nodes[0]
        self.run_command(
            ["cd ~/sedd-training && docker-compose -f docker/docker-compose.workstation.yml down"],
            f"Stopping worker on {worker.hostname}",
            "worker",
        )

        # Stop NAS services (optional, keep storage running)
        nas_choice = input("Stop NAS storage services? (y/N): ").lower()
        if nas_choice == "y":
            self.run_command(
                [
                    "cd /volume1/docker/sedd-training && docker-compose -f docker/docker-compose.storage.yml down"
                ],
                "Stopping NAS services",
                "nas",
            )

        print("✅ Services stopped")

    def upload_datasets(self):
        """Upload sample datasets to S3."""
        print("📤 Uploading sample datasets to S3...")

        success = self.run_command(
            [
                "cd /volume1/docker/sedd-training && docker-compose -f docker/docker-compose.storage.yml --profile upload up"
            ],
            "Uploading datasets to S3",
            "nas",
        )

        if success:
            print("✅ Sample datasets uploaded!")
        else:
            print("❌ Dataset upload failed")

        return success


def main():
    parser = argparse.ArgumentParser(
        description="Distributed Docker training setup for SEDD + SmolLM3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python setup_distributed_docker.py --setup     # Initial setup
  python setup_distributed_docker.py --start     # Start all services
  python setup_distributed_docker.py --train 1   # Start training stage 1
  python setup_distributed_docker.py --upload    # Upload sample datasets
  python setup_distributed_docker.py --status    # Check status
  python setup_distributed_docker.py --stop      # Stop everything
        """,
    )

    parser.add_argument("--setup", action="store_true", help="Set up infrastructure")
    parser.add_argument("--start", action="store_true", help="Start all services")
    parser.add_argument(
        "--train", type=int, metavar="STAGE", help="Start training (specify stage 1-3)"
    )
    parser.add_argument("--upload", action="store_true", help="Upload sample datasets")
    parser.add_argument("--status", action="store_true", help="Check service status")
    parser.add_argument("--stop", action="store_true", help="Stop all services")

    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help()
        return 0

    print("🐳 SEDD + SmolLM3 Distributed Docker Training")
    print("=" * 60)

    manager = DistributedDockerManager()

    success = True

    if args.setup:
        success = manager.setup_infrastructure()

    if args.start:
        success = manager.start_services() and success

    if args.upload:
        success = manager.upload_datasets() and success

    if args.train:
        success = manager.start_training(args.train) and success

    if args.status:
        manager.check_status()

    if args.stop:
        manager.stop_services()

    if success:
        print("\n✅ Operations completed successfully!")
        if args.start or args.train:
            print("\n📋 Quick Commands:")
            print("• Monitor training: docker-compose logs -f trainer")
            print(f"• Ray dashboard: http://localhost:{manager.config.ray_dashboard_port}")
            print(f"• MinIO console: http://{manager.config.nas_hostname}:9001")
            print("• Stop training: python setup_distributed_docker.py --stop")
        return 0
    else:
        print("\n❌ Some operations failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
