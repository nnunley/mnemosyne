#!/usr/bin/env python3
"""
Simple Ray Training with Fixed Imports.

Direct approach to fix the module import issues without complex packaging.
"""

import os
import sys
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """Simple Ray training with fixed imports."""
    
    # Ensure proper Python path
    sys.path.insert(0, "/home/ray")
    
    logger.info("🚀 Starting simplified Ray training...")
    logger.info(f"Python path: {sys.path[:3]}")
    logger.info(f"Current directory: {os.getcwd()}")
    
    # Test imports
    try:
        from src.config.training_config import TrainingConfigComplete
        from src.training.strategies import RayStrategy
        from src.training.trainer import SEDDTrainer
        from src.training.staged_trainer import MultiStageTrainer
        logger.info("✅ All imports successful")
    except ImportError as e:
        logger.error(f"❌ Import failed: {e}")
        return 1
    
    # Submit job directly to Ray
    import ray
    
    # Connect to Ray cluster
    ray.init(address="auto")
    logger.info("✅ Connected to Ray cluster")
    
    # Submit the training job using ray job submit
    job_id = f"production-training-simple-{os.environ.get('TIMESTAMP', 'test')}"
    
    # Use ray job submit to run the training
    cmd = [
        "python", "train.py",
        "--mode=ray",
        "--config=configs/stage1_smollm_schedule.yaml.j2",
        "--environment=cluster",
        "--steps=50000"
    ]
    
    logger.info(f"🎯 Submitting job: {' '.join(cmd)}")
    
    # Submit using Ray's job submission API
    from ray.job_submission import JobSubmissionClient
    
    client = JobSubmissionClient("http://localhost:8265")
    
    job_id = client.submit_job(
        entrypoint=" ".join(cmd),
        job_id=job_id,
        runtime_env={
            "working_dir": "/home/ray",
            "env_vars": {
                "PYTHONPATH": "/home/ray:$PYTHONPATH"
            }
        }
    )
    
    logger.info(f"✅ Job submitted: {job_id}")
    
    # Monitor job status
    import time
    while True:
        status = client.get_job_status(job_id)
        logger.info(f"🔄 Job status: {status}")
        
        if status in ["SUCCEEDED", "FAILED", "STOPPED"]:
            break
            
        time.sleep(30)  # Check every 30 seconds
    
    # Get final logs
    logs = client.get_job_logs(job_id)
    logger.info(f"📝 Final logs:\n{logs}")
    
    ray.shutdown()
    return 0

if __name__ == "__main__":
    sys.exit(main())