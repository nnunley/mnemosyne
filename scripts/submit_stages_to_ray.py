#!/usr/bin/env python3
"""
Submit training stages to Ray cluster with intelligent resource allocation.
"""

import ray
import os
import time
from ray import job_submission

def submit_stage_group(stages, gpu_count, ray_address):
    """Submit a group of stages with specific GPU requirements."""
    
    client = job_submission.JobSubmissionClient(ray_address)
    
    runtime_env = {
        "pip": ["torch", "numpy", "mlflow", "psutil"],
        "env_vars": {
            "MLFLOW_TRACKING_URI": os.getenv("MLFLOW_TRACKING_URI", "http://<gpu-host>:30500"),
            "PERPLEXITY_THRESHOLD_PERCENT": os.getenv("PERPLEXITY_THRESHOLD_PERCENT", "15.0"),
            "STAGES": f"{stages[0]}-{stages[-1]}",
            "RAY_GPUS": str(gpu_count)
        }
    }
    
    entrypoint = f"""
    python train_clean_end_to_end_stages_1_10.py \
        --start-stage {stages[0]} \
        --end-stage {stages[-1]} \
        --num-gpus {gpu_count} \
        --use-ray-distributed
    """
    
    job_id = client.submit_job(
        entrypoint=entrypoint,
        runtime_env=runtime_env,
        metadata={
            "name": f"stages-{stages[0]}-{stages[-1]}",
            "stages": ",".join(map(str, stages)),
            "gpu_count": gpu_count
        }
    )
    
    print(f"✅ Submitted stages {stages[0]}-{stages[-1]} with {gpu_count} GPU(s)")
    print(f"   Job ID: {job_id}")
    
    return job_id

def main():
    ray_address = os.getenv("RAY_ADDRESS", "ray://sedd-ray-cluster-head-svc:10001")
    
    # Stage groupings with optimal GPU allocation
    stage_groups = [
        # Early stages: Single GPU, fast iteration
        {"stages": [1, 2, 3], "gpus": 1, "priority": "low"},
        
        # Mid stages: Start distributed
        {"stages": [4, 5, 6], "gpus": 2, "priority": "medium"},
        
        # Late stages: Full scale
        {"stages": [7, 8, 9, 10], "gpus": 2, "priority": "high"}
    ]
    
    print("🚀 Submitting training stages to Ray cluster")
    print(f"   Ray address: {ray_address}")
    print("=" * 60)
    
    job_ids = []
    for group in stage_groups:
        job_id = submit_stage_group(
            stages=group["stages"],
            gpu_count=group["gpus"],
            ray_address=ray_address
        )
        job_ids.append(job_id)
        time.sleep(2)  # Stagger submissions
    
    print("\n📊 Monitoring jobs...")
    client = job_submission.JobSubmissionClient(ray_address)
    
    # Monitor all jobs
    while True:
        all_done = True
        print("\n" + "=" * 60)
        
        for job_id in job_ids:
            status = client.get_job_status(job_id)
            info = client.get_job_info(job_id)
            
            print(f"Job {job_id[:8]}... ({info.metadata.get('name', 'unknown')}): {status.value}")
            
            if status not in [job_submission.JobStatus.SUCCEEDED, job_submission.JobStatus.FAILED]:
                all_done = False
        
        if all_done:
            break
        
        time.sleep(30)
    
    print("\n✅ All stage groups completed!")
    
    # Collect results
    for job_id in job_ids:
        logs = client.get_job_logs(job_id)
        print(f"\n📄 Logs for {job_id[:8]}...")
        print(logs[:500] + "..." if len(logs) > 500 else logs)

if __name__ == "__main__":
    main()