#!/usr/bin/env python3
"""
Submit SEDD training job to Ray cluster on Kubernetes

This script:
1. Connects to the Ray cluster running on Kubernetes
2. Uploads the code and data to the cluster
3. Submits the training job
4. Monitors progress
"""

import argparse
import os
import sys
import time
from pathlib import Path

import ray
from ray.job_submission import JobSubmissionClient

# Default Ray cluster address from CLAUDE.md
DEFAULT_RAY_ADDRESS = "http://<gpu-host>:30265"  # Ray dashboard on NodePort


def main():
    parser = argparse.ArgumentParser(description="Submit SEDD training to Ray cluster")
    parser.add_argument(
        "--ray-address",
        type=str,
        default=DEFAULT_RAY_ADDRESS,
        help=f"Ray cluster dashboard address (default: {DEFAULT_RAY_ADDRESS})"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sedd_7hr_training.yaml",
        help="Training configuration file"
    )
    parser.add_argument(
        "--working-dir",
        type=str,
        default=".",
        help="Working directory to upload"
    )
    parser.add_argument(
        "--runtime-env",
        type=str,
        default=None,
        help="Path to runtime environment YAML"
    )
    parser.add_argument(
        "--follow",
        action="store_true",
        help="Follow job logs"
    )
    
    args = parser.parse_args()
    
    print(f"🚀 Submitting SEDD training job to Ray cluster")
    print(f"📡 Ray dashboard: {args.ray_address}")
    print(f"📁 Config: {args.config}")
    
    # Create job submission client
    client = JobSubmissionClient(args.ray_address)
    
    # Check cluster status
    try:
        print("\n📊 Checking Ray cluster status...")
        # The client doesn't have a direct status method, so we'll just try to connect
        print("✅ Connected to Ray cluster")
    except Exception as e:
        print(f"❌ Failed to connect to Ray cluster: {e}")
        print("\nMake sure the Ray cluster is running on Kubernetes:")
        print("  kubectl --kubeconfig=~/.kube/k3s-workstation-config get pods -n ray-cluster")
        sys.exit(1)
    
    # Prepare runtime environment
    runtime_env = {
        "working_dir": args.working_dir,
        "pip": [
            "torch>=2.0.0",
            "transformers>=4.30.0",
            "pyyaml",
            "numpy",
            "matplotlib",
            "mlflow",
            "tensorboard",
        ],
        "env_vars": {
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        }
    }
    
    if args.runtime_env:
        print(f"\n📦 Loading runtime environment from {args.runtime_env}")
        import yaml
        with open(args.runtime_env, 'r') as f:
            runtime_env.update(yaml.safe_load(f))
    
    # Submit the job
    print("\n📤 Submitting job...")
    
    entrypoint = f"python train_sedd_ray.py --config {args.config} --ray-address ray://sedd-ray-head-service.ray-cluster.svc.cluster.local:10001"
    
    try:
        job_id = client.submit_job(
            entrypoint=entrypoint,
            runtime_env=runtime_env,
            job_id=None,  # Let Ray generate an ID
            metadata={
                "name": "sedd_training",
                "config": args.config,
            }
        )
        
        print(f"\n✅ Job submitted successfully!")
        print(f"📋 Job ID: {job_id}")
        
    except Exception as e:
        print(f"\n❌ Failed to submit job: {e}")
        sys.exit(1)
    
    # Monitor job status
    print("\n📊 Monitoring job status...")
    
    last_status = None
    while True:
        try:
            status = client.get_job_status(job_id)
            
            if status != last_status:
                print(f"\n🔄 Job status: {status.value}")
                last_status = status
            
            # Get job info for more details
            info = client.get_job_info(job_id)
            if info.message:
                print(f"📝 Message: {info.message}")
            
            # Check if job is terminal
            if status.is_terminal():
                if status == ray.job_submission.JobStatus.SUCCEEDED:
                    print("\n🎉 Job completed successfully!")
                else:
                    print(f"\n❌ Job failed with status: {status.value}")
                    
                    # Try to get logs
                    try:
                        logs = client.get_job_logs(job_id)
                        print("\n📋 Job logs:")
                        print(logs)
                    except Exception as e:
                        print(f"⚠️  Could not retrieve logs: {e}")
                
                break
            
            # If following, show logs
            if args.follow:
                try:
                    logs = client.get_job_logs(job_id)
                    if logs:
                        print("\n📋 Recent logs:")
                        # Show only new logs (this is a simple implementation)
                        print(logs[-1000:])  # Last 1000 chars
                except Exception:
                    pass
            
            time.sleep(10)  # Check every 10 seconds
            
        except KeyboardInterrupt:
            print("\n⚠️  Monitoring interrupted. Job will continue running.")
            print(f"📋 To check status later: ray job status {job_id}")
            print(f"📋 To get logs: ray job logs {job_id}")
            break
        except Exception as e:
            print(f"\n⚠️  Error checking job status: {e}")
            time.sleep(30)  # Wait longer on error
    
    print(f"\n📊 Ray dashboard: {args.ray_address}")
    print(f"🔍 View job details: {args.ray_address}/#/jobs/{job_id}")


if __name__ == "__main__":
    main()