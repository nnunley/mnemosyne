#!/usr/bin/env python3
"""
Deploy Enhanced Code Dataset System
===================================

This script deploys the complete enhanced code dataset system that transforms
our 486MB mostly-Python dataset into a balanced 8-10GB multilingual corpus.

Features:
- Learn X in Y Minutes extraction (100+ languages, 20+ natural languages)
- Rosetta Code cross-language problem solving (1,329 tasks)
- Multilingual documentation generation
- Ray-based distributed processing
- Quality validation and language balancing
- Integration with existing Mnemosyne training

Created by parallel Claude agents for maximum diversity and quality.
"""

import os
import subprocess
import sys
import time
from pathlib import Path


def run_command(cmd, description):
    """Run a command and handle errors gracefully."""
    print(f"\n🔧 {description}")
    print(f"   Command: {cmd}")

    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"   ✅ Success!")
            if result.stdout.strip():
                print(f"   Output: {result.stdout.strip()}")
        else:
            print(f"   ❌ Error: {result.stderr}")
            return False
        return True
    except Exception as e:
        print(f"   ❌ Exception: {e}")
        return False


def check_prerequisites():
    """Check if required tools are available."""
    print("📋 Checking prerequisites...")

    required_tools = [
        ("kubectl", "kubectl version --client"),
        ("python", "python --version"),
        ("ray", "python -c 'import ray; print(ray.__version__)'"),
    ]

    all_good = True
    for tool, check_cmd in required_tools:
        if not run_command(check_cmd, f"Checking {tool}"):
            all_good = False

    return all_good


def deploy_kubernetes_resources():
    """Deploy all Kubernetes resources."""
    print("\n🚀 Deploying Kubernetes resources...")

    k8s_files = [
        "k8s/code-dataset-orchestration-cronjob.yaml",
        "k8s/orchestration-monitoring-dashboard.yaml",
        "k8s/rosetta-code-extraction-job.yaml",
    ]

    for k8s_file in k8s_files:
        if Path(k8s_file).exists():
            if not run_command(f"kubectl apply -f {k8s_file}", f"Deploying {k8s_file}"):
                return False
        else:
            print(f"   ⚠️  Warning: {k8s_file} not found, skipping")

    return True


def install_python_dependencies():
    """Install required Python packages."""
    print("\n📦 Installing Python dependencies...")

    requirements = [
        "requests",
        "beautifulsoup4",
        "lxml",
        "nltk",
        "transformers",
        "datasets",
        "ray[default]",
        "aiohttp",
        "tqdm",
        "pyyaml",
        "boto3",
        "mlflow",
        "aim",
        "prometheus-client",
    ]

    pip_cmd = f"pip install {' '.join(requirements)}"
    return run_command(pip_cmd, "Installing Python packages")


def start_ray_cluster():
    """Ensure Ray cluster is running."""
    print("\n🎯 Checking Ray cluster...")

    # Check if Ray head service is available
    check_ray = "kubectl get service ray-head-service -n ray-cluster"
    if run_command(check_ray, "Checking Ray cluster"):
        print("   ✅ Ray cluster is available")
        return True
    else:
        print("   ⚠️  Ray cluster not found, deploying...")
        return run_command(
            "kubectl apply -f kustomize/base/ray-cluster-simple.yaml", "Deploying Ray cluster"
        )


def run_initial_extraction():
    """Run the initial data extraction process."""
    print("\n📊 Starting initial data extraction...")

    # Set environment variables for S3 access
    env_vars = {
        "S3_ENDPOINT_URL": "http://<gpu-host>:31040",
        "AWS_ACCESS_KEY_ID": "admin",
        "AWS_SECRET_ACCESS_KEY": "admin_secret",
    }

    env_string = " ".join([f"{k}={v}" for k, v in env_vars.items()])

    # Run the orchestration script
    cmd = f"{env_string} python scripts/orchestrate_code_dataset.py --mode initial"
    return run_command(cmd, "Running initial dataset extraction")


def print_access_info():
    """Print information about accessing the deployed system."""
    print("\n" + "=" * 60)
    print("🎉 Enhanced Code Dataset System Deployed!")
    print("=" * 60)

    print("\n📊 Access Points:")
    print("   Ray Dashboard:      http://<gpu-host>:30265")
    print("   MLflow Tracking:    http://<gpu-host>:30500")
    print("   Aim Tracking:       http://<gpu-host>:30480")
    print("   Prometheus:         http://<gpu-host>:30090")
    print("   Grafana:            http://<gpu-host>:30301")

    print("\n📈 Dataset Statistics:")
    print("   Current: 486MB (99% Python)")
    print("   Target:  8-10GB (20% Python, 50+ languages)")
    print("   Sources: Learn X + Rosetta Code + Multilingual docs")

    print("\n🔧 Usage Commands:")
    print("   # Monitor progress")
    print("   kubectl logs -f job/code-dataset-orchestration -n ray-cluster")
    print("")
    print("   # Train with new dataset")
    print("   python scripts/train_with_orchestrated_dataset.py")
    print("")
    print("   # Manual extraction")
    print("   python scripts/extract_learnxy_data.py")
    print("   python scripts/extract_rosetta_data.py")
    print("   python scripts/create_multilingual_dataset.py")

    print("\n🔄 Automatic Updates:")
    print("   Weekly CronJob will update datasets automatically")
    print("   Check status: kubectl get cronjobs -n ray-cluster")

    print("\n📚 Documentation:")
    print("   docs/code_dataset_orchestration.md")
    print("   docs/enhanced_dataset_implementation_guide.md")


def main():
    """Main deployment function."""
    print("🌟 Enhanced Code Dataset System Deployment")
    print("==========================================")
    print("Transforming 486MB Python → 8GB Multilingual Code Corpus")
    print("Created by parallel Claude agents for maximum diversity\n")

    # Check prerequisites
    if not check_prerequisites():
        print("❌ Prerequisites check failed. Please install missing tools.")
        sys.exit(1)

    # Install Python dependencies
    if not install_python_dependencies():
        print("❌ Failed to install Python dependencies.")
        sys.exit(1)

    # Start Ray cluster
    if not start_ray_cluster():
        print("❌ Failed to start Ray cluster.")
        sys.exit(1)

    # Deploy Kubernetes resources
    if not deploy_kubernetes_resources():
        print("❌ Failed to deploy Kubernetes resources.")
        sys.exit(1)

    # Wait for deployments to be ready
    print("\n⏳ Waiting for deployments to be ready...")
    time.sleep(30)

    # Run initial extraction (optional)
    response = input("\n🤔 Run initial data extraction now? (y/N): ")
    if response.lower() == "y":
        if not run_initial_extraction():
            print("⚠️  Initial extraction failed, but system is deployed.")
            print("   You can run it manually later.")

    # Print access information
    print_access_info()

    print("\n✅ Deployment complete!")
    print("🚀 Your Mnemosyne model can now train on diverse, multilingual code!")


if __name__ == "__main__":
    main()
