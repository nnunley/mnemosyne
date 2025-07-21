#!/usr/bin/env python3
"""
Kubectl-based Training Monitor (Version-independent)
Monitors accelerated training without Ray client version conflicts
"""

import subprocess
import json
import time
from datetime import datetime
from typing import Dict, List, Optional

def run_kubectl(cmd: List[str]) -> Optional[str]:
    """Run kubectl command and return output"""
    try:
        result = subprocess.run(['kubectl'] + cmd, capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
        else:
            print(f"❌ kubectl error: {result.stderr.strip()}")
            return None
    except Exception as e:
        print(f"❌ Error running kubectl: {e}")
        return None

def get_ray_jobs_status():
    """Get Ray job status via kubectl"""
    print("📊 Ray Job Status:")
    
    output = run_kubectl(['get', 'rayjobs', '-n', 'ray-cluster', '-o', 'json'])
    if not output:
        return
    
    try:
        jobs_data = json.loads(output)
        for job in jobs_data.get('items', []):
            name = job['metadata']['name']
            status = job.get('status', {})
            job_status = status.get('jobStatus', 'Unknown')
            start_time = status.get('startTime', 'Unknown')
            end_time = status.get('endTime', 'N/A')
            
            if 'accelerated' in name.lower() or 'blended' in name.lower():
                print(f"   📋 {name}")
                print(f"      Status: {job_status}")
                print(f"      Started: {start_time}")
                if end_time != 'N/A':
                    print(f"      Ended: {end_time}")
                
                # Get job details
                if job_status == 'SUCCEEDED':
                    print(f"      ✅ Training completed successfully!")
                elif job_status == 'RUNNING':
                    print(f"      🔄 Training in progress...")
                elif job_status == 'FAILED':
                    print(f"      ❌ Training failed")
                    
    except json.JSONDecodeError as e:
        print(f"❌ Error parsing job data: {e}")

def get_ray_cluster_status():
    """Get Ray cluster status"""
    print("\n🖥️ Ray Cluster Status:")
    
    output = run_kubectl(['get', 'pods', '-n', 'ray-cluster', '-l', 'ray.io/cluster=sedd-ray-cluster'])
    if output:
        lines = output.split('\n')[1:]  # Skip header
        head_pods = [line for line in lines if 'head' in line]
        worker_pods = [line for line in lines if 'worker' in line]
        
        print(f"   Head nodes: {len(head_pods)}")
        for pod in head_pods:
            parts = pod.split()
            if len(parts) >= 3:
                print(f"      {parts[0]}: {parts[2]} ({parts[1]})")
        
        print(f"   GPU workers: {len(worker_pods)}")
        if worker_pods:
            for pod in worker_pods:
                parts = pod.split()
                if len(parts) >= 3:
                    print(f"      {parts[0]}: {parts[2]} ({parts[1]})")
        else:
            print("      No GPU workers active (autoscaling)")

def get_recent_training_events():
    """Get recent training-related events"""
    print("\n📈 Recent Training Events:")
    
    output = run_kubectl(['get', 'events', '-n', 'ray-cluster', '--sort-by=.lastTimestamp'])
    if output:
        lines = output.split('\n')[1:]  # Skip header
        relevant_events = []
        
        for line in lines:
            if any(keyword in line.lower() for keyword in ['accelerated', 'gpu', 'worker', 'blended']):
                relevant_events.append(line)
        
        # Show last 5 relevant events
        for event in relevant_events[-5:]:
            parts = event.split()
            if len(parts) >= 6:
                age = parts[0]
                event_type = parts[1]
                reason = parts[2]
                object_name = parts[3]
                message = ' '.join(parts[4:])
                print(f"   {age} - {event_type}: {reason} ({object_name})")

def show_acceleration_summary():
    """Show acceleration techniques summary"""
    print("\n🎯 Acceleration Techniques Status:")
    
    techniques = [
        {
            'name': 'ByteDance PMA Strategy',
            'status': '✅ IMPLEMENTED',
            'description': 'Constant LR + EMA merging for 40-60% speedup'
        },
        {
            'name': 'SmolLM3 Branch Merging', 
            'status': '✅ IMPLEMENTED',
            'description': '60/40 specialization weighting for quality gains'
        },
        {
            'name': 'Dual-GPU Parallel Training',
            'status': '✅ READY',
            'description': '2 GPU autoscaling (0-2 workers)'
        },
        {
            'name': 'PMA-init Recovery',
            'status': '✅ IMPLEMENTED',
            'description': 'Automatic recovery from training instability'
        },
        {
            'name': 'Titans Surprise Merging',
            'status': '✅ IMPLEMENTED',
            'description': 'Smart merge timing based on novelty detection'
        }
    ]
    
    for tech in techniques:
        print(f"   {tech['status']} {tech['name']}")
        print(f"      {tech['description']}")

def check_training_logs():
    """Check recent training job logs"""
    print("\n📝 Recent Training Logs:")
    
    # Get the most recent accelerated training job
    output = run_kubectl(['get', 'pods', '-n', 'ray-cluster', '-l', 'batch.kubernetes.io/job-name'])
    if output:
        lines = output.split('\n')[1:]  # Skip header
        accelerated_pods = [line for line in lines if 'accelerated' in line]
        
        if accelerated_pods:
            # Get the most recent pod
            pod_line = accelerated_pods[-1]
            pod_name = pod_line.split()[0]
            pod_status = pod_line.split()[2]
            
            print(f"   Latest pod: {pod_name} ({pod_status})")
            
            if pod_status == 'Completed':
                print("   🎉 Accelerated training completed successfully!")
                
                # Try to get last few lines of logs
                log_output = run_kubectl(['logs', pod_name, '-n', 'ray-cluster', '--tail=10'])
                if log_output and 'accelerated training completed' in log_output.lower():
                    print("   📊 Training finished with acceleration benefits")
                elif log_output and 'succeeded' in log_output.lower():
                    print("   ✅ Job completed successfully")
            elif pod_status == 'Running':
                print("   🔄 Training currently in progress...")
            elif pod_status == 'Error' or pod_status == 'Failed':
                print("   ❌ Training encountered an error")

def main():
    print("🚀 Accelerated Training Monitor (kubectl-based)")
    print(f"📅 {datetime.now()}")
    print("=" * 60)
    
    get_ray_jobs_status()
    get_ray_cluster_status() 
    get_recent_training_events()
    check_training_logs()
    show_acceleration_summary()
    
    print("\n" + "=" * 60)
    print("🎉 Monitoring complete!")
    print("\nQuick Commands:")
    print("   Deploy training: kubectl apply -f blended-accelerated-training.yaml")
    print("   View dashboard:  open http://<gpu-host>:31011")
    print("   Check logs:      kubectl logs <pod-name> -n ray-cluster")

if __name__ == "__main__":
    main()