#!/usr/bin/env python3
"""
Stage 1 SEDD Training Launcher
Self-contained script that handles the training without complex imports
"""

import os
import subprocess
import sys
import tempfile

import ray


def create_training_package():
    """Create a minimal package that can be imported in Ray"""
    package_script = """#!/usr/bin/env python3
import os
import sys
import ray
import torch
import mlflow
from datetime import datetime

# Add the source directory to Python path
sys.path.insert(0, "/tmp/sedd_src")

print("🚀 SEDD Stage 1 Training Launcher")
print(f"📅 Date: {datetime.now()}")
print(f"🐍 Python: {sys.version}")
print(f"🔥 PyTorch: {torch.__version__}")

# Environment setup
os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow-server.mlflow.svc.cluster.local:5000"
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
os.environ["AWS_ACCESS_KEY_ID"] = "any"
os.environ["AWS_SECRET_ACCESS_KEY"] = "any"
os.environ["PYTHONPATH"] = "/tmp/sedd_src:" + os.environ.get("PYTHONPATH", "")

# Connect to Ray if not already connected
if not ray.is_initialized():
    ray.init()

print(f"📊 Ray resources: {ray.cluster_resources()}")

# Now import and run the actual training
try:
    # Import the training module
    from train import main

    # Run training with the production config
    config_path = "/tmp/sedd_src/configs/sedd_exercism_production.yaml"
    sys.argv = ["train.py", "--config", config_path]

    print("🎯 Starting Stage 1 SEDD training...")
    main()

except Exception as e:
    print(f"❌ Training failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
"""
    return package_script


def main():
    print("📦 Creating Stage 1 SEDD training package...")

    # Create the training script
    training_script = create_training_package()

    # Write to temporary file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(training_script)
        script_path = f.name

    # Create a tar archive of the source code
    print("📦 Creating source code archive...")
    archive_path = "/tmp/sedd_src.tar.gz"
    subprocess.run(
        [
            "tar",
            "-czf",
            archive_path,
            "--exclude",
            "__pycache__",
            "--exclude",
            "*.pyc",
            "--exclude",
            ".git",
            "--exclude",
            "*.pth",
            "--exclude",
            "*.bin",
            "-C",
            "/home/user/development/diffusion_model",
            "src",
            "configs",
            "train.py",
            "setup.py",
        ],
        check=True,
    )

    # Submit to Ray cluster
    print("🚀 Submitting to Ray cluster...")

    ray_command = [
        "ray",
        "job",
        "submit",
        "--address",
        "http://<gpu-host>:31011",
        "--runtime-env-json",
        f'{{"working_dir": "{archive_path}", "pip": ["torch>=2.0.0", "transformers>=4.30.0", "datasets>=2.14.0", "mlflow>=2.9.0", "einops", "scipy", "omegaconf", "pydantic", "tensorboard>=2.16.0", "accelerate", "sentencepiece", "jax", "jaxlib", "tiktoken", "wandb"]}}',
        "--",
        "bash",
        "-c",
        f"""
        # Extract the source code
        cd /tmp && tar -xzf sedd_src.tar.gz

        # Run the training script
        python {script_path}
        """,
    ]

    # Execute the command
    result = subprocess.run(ray_command, capture_output=True, text=True)

    if result.returncode == 0:
        print("✅ Job submitted successfully!")
        print(f"Job ID: {result.stdout.strip()}")
    else:
        print(f"❌ Job submission failed: {result.stderr}")
        sys.exit(1)


if __name__ == "__main__":
    main()
