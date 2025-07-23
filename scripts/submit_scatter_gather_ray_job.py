#!/usr/bin/env python3
"""
Submit scatter/gather PMA training as a Ray job
This properly packages and submits the job to the Ray cluster
"""

import os
import tempfile
import shutil
import subprocess
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_job_package():
    """Create a job package with all necessary files"""
    
    # Create temporary directory for job files
    job_dir = tempfile.mkdtemp(prefix="scatter_gather_job_")
    logger.info(f"Creating job package in {job_dir}")
    
    # Copy necessary files
    files_to_copy = [
        "scripts/scatter_gather_pma.py",
        "scripts/focused_roadmap_implementation.py", 
        "scripts/professional_tokenizer.py",
        "scripts/realistic_tokenizer.py"
    ]
    
    for file_path in files_to_copy:
        if os.path.exists(file_path):
            shutil.copy(file_path, job_dir)
            logger.info(f"  Added {os.path.basename(file_path)}")
    
    # Create the main job script
    main_script = """#!/usr/bin/env python3
import subprocess
import sys
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set environment variables
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['MLFLOW_TRACKING_URI'] = 'http://mlflow-server.mlflow.svc.cluster.local:5000'

# Install dependencies
logger.info("Installing dependencies...")
deps = ["torch", "transformers", "mlflow", "numpy", "psutil", "accelerate"]
for dep in deps:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", dep])

# Import and run scatter/gather
logger.info("Starting scatter/gather PMA training...")

from scatter_gather_pma import ScatterGatherConfig, ScatterGatherOrchestrator

# Production configuration
config = ScatterGatherConfig(
    # Model architecture - realistic size
    vocab_size=50257,
    hidden_size=768,
    num_layers=12,
    num_heads=12,
    
    # Training parameters  
    batch_size=8,
    sequence_length=256,
    steps_per_checkpoint=25,
    num_generations=12,  # 300 total steps
    learning_rate=3e-4,
    
    # Scatter/gather parameters
    num_workers=4,
    merge_alpha=0.7,
    fault_tolerance=True,
    min_workers_for_merge=2,
    
    # MLflow
    mlflow_uri="http://mlflow-server.mlflow.svc.cluster.local:5000",
    experiment_name="scatter-gather-pma-ray-job",
    
    # Ray resources
    gpu_per_worker=0.5,  # 2 GPUs / 4 workers
    cpu_per_worker=4
)

# Run training
orchestrator = ScatterGatherOrchestrator(config)
results = orchestrator.train()

logger.info(f"\\n🎉 Training Complete!")
logger.info(f"Final perplexity: {results['final_perplexity']:.2f}")
logger.info(f"Total time: {results['total_time']:.1f}s")
logger.info(f"Worker efficiency: {results['worker_efficiency']:.1%}")

# Estimate speedup
sequential_estimate = 300 * 2  # ~2s per step
speedup = sequential_estimate / results['total_time']
logger.info(f"Estimated speedup vs sequential: {speedup:.2f}x")
"""
    
    with open(os.path.join(job_dir, "main.py"), "w") as f:
        f.write(main_script)
    
    # Create requirements.txt
    requirements = """torch>=2.0.0
transformers>=4.30.0
mlflow>=2.5.0
numpy
psutil
accelerate
sentencepiece
"""
    
    with open(os.path.join(job_dir, "requirements.txt"), "w") as f:
        f.write(requirements)
    
    return job_dir


def submit_ray_job(job_dir):
    """Submit the job to Ray cluster"""
    
    # Ray dashboard/API is on port 31011 (8265 internal)
    RAY_ADDRESS = "http://<gpu-host>:31011"
    
    logger.info(f"\n🚀 Submitting job to Ray cluster at {RAY_ADDRESS}")
    
    # Build the ray job submit command
    cmd = [
        "ray", "job", "submit",
        "--address", RAY_ADDRESS,
        "--working-dir", job_dir,
        "--runtime-env-json", '{"pip": "./requirements.txt"}',
        "--",
        "python", "main.py"
    ]
    
    logger.info(f"Command: {' '.join(cmd)}")
    
    # Submit the job
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        logger.info("✅ Job submitted successfully!")
        logger.info(result.stdout)
        
        # Extract job ID from output
        for line in result.stdout.split('\n'):
            if 'Job ID' in line or 'job_id' in line:
                logger.info(f"📋 {line}")
        
        return True
    else:
        logger.error("❌ Job submission failed!")
        logger.error(result.stderr)
        return False


def main():
    """Main entry point"""
    
    logger.info("🎯 Scatter/Gather PMA Ray Job Submission")
    logger.info("=" * 60)
    
    # Create job package
    job_dir = create_job_package()
    
    try:
        # Submit the job
        success = submit_ray_job(job_dir)
        
        if success:
            logger.info("\n📊 Monitor your job:")
            logger.info("  Ray Dashboard: http://<gpu-host>:31011")
            logger.info("  MLflow: http://<gpu-host>:30500")
            logger.info("\n💡 Ray CLI commands:")
            logger.info("  ray job status <job_id>")
            logger.info("  ray job logs <job_id>")
            logger.info("  ray job stop <job_id>")
        
    finally:
        # Cleanup
        shutil.rmtree(job_dir)
        logger.info(f"\n🧹 Cleaned up temporary files")


if __name__ == "__main__":
    main()