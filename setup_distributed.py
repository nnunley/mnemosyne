#!/usr/bin/env python3
"""
Quick setup script for SEDD distributed training infrastructure.

This script automates the complete setup process:
1. Validates environment configuration
2. Tests connectivity to workstation
3. Sets up the workstation environment
4. Mounts NAS storage
5. Starts Ray cluster
6. Provides quick-start commands

Usage:
    python setup_distributed.py --check          # Check configuration only
    python setup_distributed.py --setup          # Full automated setup
    python setup_distributed.py --test           # Test connections only
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from infrastructure.config import load_config, print_config_summary, validate_environment
from infrastructure.distributed_training_setup import DistributedTrainingCoordinator
from infrastructure.remote_executor import RemoteExecutor, test_remote_connection


def check_configuration():
    """Check and display configuration."""
    print("🔍 Checking configuration...")
    try:
        validate_environment()
        config = load_config()
        print_config_summary(config)
        print("✅ Configuration is valid!")
        return config
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        print("\nPlease check your .env file:")
        print("1. Copy .env.example to .env")
        print("2. Update WORKSTATION_HOSTNAME, SSH_USER, and other settings")
        print("3. Ensure SSH key is properly configured")
        return None


def test_connections(config):
    """Test connections to all nodes."""
    print("\n🔗 Testing connections...")

    # Test workstation SSH
    print(f"Testing SSH to {config.workstation_hostname}...")
    if not test_remote_connection(config):
        print("❌ Connection test failed")
        return False

    print("✅ All connections successful!")
    return True


def setup_workstation(config):
    """Set up the workstation environment."""
    print("\n🛠️ Setting up workstation environment...")

    executor = RemoteExecutor(config)

    # Set up Python environment
    print("Installing dependencies on workstation...")
    if not executor.setup_workstation_environment():
        print("❌ Failed to set up workstation environment")
        return False

    # Mount NAS
    print("Mounting NAS storage...")
    if not executor.mount_nas():
        print("❌ Failed to mount NAS")
        return False

    print("✅ Workstation setup complete!")
    return True


def start_infrastructure(config):
    """Start the distributed training infrastructure."""
    print("\n🚀 Starting distributed training infrastructure...")

    # Generate infrastructure files
    coordinator = DistributedTrainingCoordinator(config)
    coordinator.setup_infrastructure()

    print("\nInfrastructure files generated!")
    print("\nNext steps:")
    print("1. On laptop (this machine): bash infrastructure/start_ray_head.sh")
    print(
        f"2. On workstation ({config.workstation_hostname}): bash infrastructure/start_ray_worker.sh"
    )
    print("3. Start training: python train_distributed.py")

    return True


def quick_setup(config):
    """Perform complete automated setup."""
    print("\n🚀 Starting complete automated setup...")

    steps = [
        ("Testing connections", lambda: test_connections(config)),
        ("Setting up workstation", lambda: setup_workstation(config)),
        ("Generating infrastructure", lambda: start_infrastructure(config)),
    ]

    for step_name, step_func in steps:
        print(f"\n📋 {step_name}...")
        if not step_func():
            print(f"❌ Failed at step: {step_name}")
            return False

    print("\n" + "=" * 60)
    print("✅ Automated setup complete!")
    print("\n🎯 Ready to train! Run these commands:")
    print("1. bash infrastructure/start_ray_head.sh")
    print("2. python train_distributed.py --stage 1")
    print(f"3. Monitor: http://localhost:{config.ray_dashboard_port}")
    print("=" * 60)

    return True


def print_quick_start_guide(config):
    """Print a quick-start guide."""
    print("\n📚 Quick Start Guide")
    print("=" * 50)
    print("\n1. 🔧 Infrastructure Setup:")
    print("   python setup_distributed.py --setup")
    print("\n2. 🚀 Start Ray Cluster:")
    print("   bash infrastructure/start_ray_head.sh")
    print("\n3. 🔗 Connect Workstation:")
    print(f"   ssh {config.ssh_user}@{config.workstation_hostname}")
    print("   bash infrastructure/start_ray_worker.sh")
    print("\n4. 🏋️ Start Training:")
    print("   python train_distributed.py --stage 1")
    print("\n5. 📊 Monitor Progress:")
    print(f"   Ray Dashboard: http://localhost:{config.ray_dashboard_port}")
    if config.wandb_api_key:
        print(f"   Weights & Biases: https://wandb.ai/{config.wandb_project}")
    print("\n6. 🛑 Stop Everything:")
    print("   ray stop  # On both machines")
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(
        description="Setup SEDD distributed training infrastructure",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python setup_distributed.py --check    # Check configuration
  python setup_distributed.py --test     # Test connections
  python setup_distributed.py --setup    # Full automated setup
  python setup_distributed.py --guide    # Show quick-start guide
        """,
    )

    parser.add_argument("--check", action="store_true", help="Check configuration only")
    parser.add_argument("--test", action="store_true", help="Test connections only")
    parser.add_argument("--setup", action="store_true", help="Perform full automated setup")
    parser.add_argument("--guide", action="store_true", help="Show quick-start guide")

    args = parser.parse_args()

    # If no arguments, show help
    if not any(vars(args).values()):
        parser.print_help()
        return 0

    print("🤖 SEDD + SmolLM3 Distributed Training Setup")
    print("=" * 60)

    # Check configuration first
    config = check_configuration()
    if not config:
        return 1

    success = True

    if args.check:
        # Configuration already checked above
        pass

    elif args.test:
        success = test_connections(config)

    elif args.setup:
        success = quick_setup(config)

    elif args.guide:
        print_quick_start_guide(config)

    if success:
        print("\n✅ Setup completed successfully!")
        if not args.guide:
            print("\nRun 'python setup_distributed.py --guide' for next steps.")
        return 0
    else:
        print("\n❌ Setup failed!")
        print("Check the error messages above and fix any issues.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
