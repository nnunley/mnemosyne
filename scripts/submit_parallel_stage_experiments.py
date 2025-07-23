#!/usr/bin/env python3
"""
Submit parallel stage experiments to Ray cluster.
Each GPU works on a different stage/configuration independently.
"""

import ray
import os
import time
import json
from ray import job_submission
from typing import List, Dict, Any

class ParallelStageSubmitter:
    """Submit different training stages to run in parallel on different GPUs."""
    
    def __init__(self, ray_address: str = None):
        self.ray_address = ray_address or os.getenv(
            "RAY_ADDRESS", 
            "ray://sedd-ray-cluster-head-svc:10001"
        )
        self.client = job_submission.JobSubmissionClient(self.ray_address)
        
    def create_stage_experiment(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Create a single-GPU experiment for a specific stage configuration."""
        
        runtime_env = {
            "pip": ["torch", "numpy", "mlflow", "psutil"],
            "env_vars": {
                "MLFLOW_TRACKING_URI": "http://<gpu-host>:30500",
                "MLFLOW_EXPERIMENT_NAME": f"stage-{config['stage']}-threshold-{config['threshold']}",
                "CUDA_VISIBLE_DEVICES": "0",  # Ray will handle GPU assignment
                **config.get("extra_env", {})
            },
            "working_dir": "/home/user/development/diffusion_model"
        }
        
        # Each job gets exactly 1 GPU
        entrypoint = f"""
        ray start --num-gpus=1
        python scripts/train_clean_end_to_end_stages_1_10.py \
            --start-stage {config['stage']} \
            --end-stage {config['stage']} \
            --perplexity-threshold {config['threshold']} \
            --batch-size {config.get('batch_size', 8)} \
            --num-gpus 1 \
            --experiment-tag "{config['tag']}"
        """
        
        return {
            "entrypoint": entrypoint,
            "runtime_env": runtime_env,
            "metadata": {
                "name": f"stage-{config['stage']}-exp-{config['tag']}",
                "stage": config['stage'],
                "threshold": config['threshold'],
                "experiment": config['tag']
            },
            "resources": {"GPU": 1}  # Exactly 1 GPU per job
        }
    
    def submit_parallel_experiments(self, experiments: List[Dict[str, Any]]) -> List[str]:
        """Submit multiple experiments to run in parallel on different GPUs."""
        
        job_ids = []
        
        print("🚀 Submitting Parallel Stage Experiments")
        print("=" * 60)
        print(f"Total experiments: {len(experiments)}")
        print(f"Each experiment gets: 1 GPU")
        print("=" * 60)
        
        for exp in experiments:
            job_config = self.create_stage_experiment(exp)
            
            job_id = self.client.submit_job(
                entrypoint=job_config["entrypoint"],
                runtime_env=job_config["runtime_env"],
                metadata=job_config["metadata"]
            )
            
            job_ids.append(job_id)
            print(f"✅ Submitted: {job_config['metadata']['name']}")
            print(f"   Stage: {exp['stage']}, Threshold: {exp['threshold']}%")
            print(f"   Job ID: {job_id}")
            print()
            
            time.sleep(1)  # Slight delay between submissions
        
        return job_ids
    
    def monitor_experiments(self, job_ids: List[str]):
        """Monitor all running experiments."""
        
        print("\n📊 Monitoring Parallel Experiments...")
        print("=" * 60)
        
        completed = set()
        failed = set()
        
        while len(completed) + len(failed) < len(job_ids):
            print(f"\n⏱️  {time.strftime('%Y-%m-%d %H:%M:%S')}")
            print("-" * 40)
            
            for job_id in job_ids:
                if job_id in completed or job_id in failed:
                    continue
                
                try:
                    status = self.client.get_job_status(job_id)
                    info = self.client.get_job_info(job_id)
                    
                    name = info.metadata.get('name', 'unknown')
                    stage = info.metadata.get('stage', '?')
                    threshold = info.metadata.get('threshold', '?')
                    
                    print(f"📍 {name}: {status.value}")
                    
                    if status == job_submission.JobStatus.SUCCEEDED:
                        completed.add(job_id)
                        print(f"   ✅ Stage {stage} completed!")
                    elif status == job_submission.JobStatus.FAILED:
                        failed.add(job_id)
                        print(f"   ❌ Stage {stage} failed!")
                        # Get error logs
                        try:
                            logs = self.client.get_job_logs(job_id)
                            print(f"   Error: {logs[-200:]}")
                        except:
                            pass
                    elif status == job_submission.JobStatus.RUNNING:
                        # Try to get current metrics
                        print(f"   🔄 Running... (Stage {stage}, Threshold {threshold}%)")
                        
                except Exception as e:
                    print(f"   ⚠️  Error checking {job_id}: {e}")
            
            print(f"\n📈 Progress: {len(completed)}/{len(job_ids)} completed, {len(failed)} failed")
            
            if len(completed) + len(failed) < len(job_ids):
                time.sleep(30)  # Check every 30 seconds
        
        return completed, failed

def main():
    """Run parallel experiments across different stages and thresholds."""
    
    # Define experiments - each will run on its own GPU
    experiments = [
        # Stage 1-3: Different thresholds
        {"stage": 1, "threshold": 10, "batch_size": 8, "tag": "low-threshold"},
        {"stage": 1, "threshold": 20, "batch_size": 8, "tag": "high-threshold"},
        
        # Stage 4-6: Different configurations  
        {"stage": 4, "threshold": 15, "batch_size": 4, "tag": "mercury-small-batch"},
        {"stage": 5, "threshold": 15, "batch_size": 8, "tag": "ttrl-standard"},
        
        # Stage 7-10: Advanced experiments
        {"stage": 7, "threshold": 12, "batch_size": 8, "tag": "perplexity-sensitive"},
        {"stage": 8, "threshold": 18, "batch_size": 4, "tag": "moe-conservative"},
    ]
    
    # With 2 GPUs, we can run 2 experiments in parallel
    # Ray will queue the rest
    
    submitter = ParallelStageSubmitter()
    
    # Submit all experiments
    job_ids = submitter.submit_parallel_experiments(experiments)
    
    # Monitor progress
    completed, failed = submitter.monitor_experiments(job_ids)
    
    # Summary
    print("\n" + "=" * 60)
    print("🎉 EXPERIMENT SUMMARY")
    print("=" * 60)
    print(f"✅ Completed: {len(completed)}")
    print(f"❌ Failed: {len(failed)}")
    
    # Get final results from MLflow
    print("\n📊 Check MLflow for detailed results:")
    print("   http://<gpu-host>:30500")
    print("\n🔍 Experiments to compare:")
    for exp in experiments:
        print(f"   - Stage {exp['stage']}: {exp['tag']} (threshold={exp['threshold']}%)")

if __name__ == "__main__":
    main()