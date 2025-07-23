#!/usr/bin/env python3
"""
Real-time training monitoring script for SEDD+Mercury pipeline
"""

import subprocess
import json
import time
import re
import sys
from datetime import datetime
from typing import Dict, List, Optional

def run_kubectl(cmd: str) -> str:
    """Run kubectl command and return output"""
    try:
        result = subprocess.run(
            f"kubectl {cmd}",
            shell=True,
            capture_output=True,
            text=True,
            timeout=10
        )
        return result.stdout.strip()
    except subprocess.TimeoutExpired:
        return ""
    except Exception as e:
        print(f"Error running kubectl: {e}")
        return ""

def get_training_pods() -> List[Dict]:
    """Get all training pods"""
    output = run_kubectl("get pods -n ray-cluster -o json")
    if not output:
        return []
    
    try:
        data = json.loads(output)
        training_pods = []
        
        for pod in data.get('items', []):
            name = pod['metadata']['name']
            if any(keyword in name for keyword in ['stage', 'training', 'sedd', 'mercury']):
                status = pod['status']['phase']
                containers = pod['status'].get('containerStatuses', [])
                ready = all(c.get('ready', False) for c in containers)
                
                training_pods.append({
                    'name': name,
                    'status': status,
                    'ready': ready,
                    'age': pod['metadata'].get('creationTimestamp', ''),
                    'experiment': pod['metadata'].get('labels', {}).get('experiment', 'unknown')
                })
        
        return training_pods
    except json.JSONDecodeError:
        return []

def parse_training_logs(pod_name: str) -> Dict:
    """Parse training logs for metrics"""
    logs = run_kubectl(f"logs {pod_name} -n ray-cluster --tail=50")
    
    metrics = {
        'stage': 'unknown',
        'current_step': None,
        'total_steps': None,
        'current_generation': None,
        'total_generations': None,
        'workers': [],
        'latest_loss': None,
        'status': 'unknown'
    }
    
    # Extract stage information
    stage_match = re.search(r'STAGE (\d+):', logs)
    if stage_match:
        metrics['stage'] = int(stage_match.group(1))
    
    # Extract generation info
    gen_match = re.search(r'Generation (\d+)/(\d+)', logs)
    if gen_match:
        metrics['current_generation'] = int(gen_match.group(1))
        metrics['total_generations'] = int(gen_match.group(2))
    
    # Extract worker progress
    worker_pattern = r'Worker (\d+) gen (\d+) step (\d+): Loss ([\d.]+)'
    for match in re.finditer(worker_pattern, logs):
        worker_id = int(match.group(1))
        generation = int(match.group(2))
        step = int(match.group(3))
        loss = float(match.group(4))
        
        # Update or add worker info
        worker_found = False
        for worker in metrics['workers']:
            if worker['id'] == worker_id:
                worker['step'] = step
                worker['loss'] = loss
                worker['generation'] = generation
                worker_found = True
                break
        
        if not worker_found:
            metrics['workers'].append({
                'id': worker_id,
                'step': step,
                'loss': loss,
                'generation': generation
            })
    
    # Get latest loss and step
    if metrics['workers']:
        latest_worker = max(metrics['workers'], key=lambda w: w['step'])
        metrics['latest_loss'] = latest_worker['loss']
        metrics['current_step'] = latest_worker['step']
    
    # Determine status
    if 'complete' in logs.lower():
        metrics['status'] = 'completed'
    elif 'failed' in logs.lower() or 'error' in logs.lower():
        metrics['status'] = 'failed'
    elif metrics['workers']:
        metrics['status'] = 'training'
    elif 'installing' in logs.lower():
        metrics['status'] = 'installing'
    else:
        metrics['status'] = 'starting'
    
    return metrics

def display_training_status():
    """Display real-time training status"""
    print("\n🚀 SEDD+Mercury Training Monitor")
    print("=" * 70)
    
    while True:
        try:
            # Clear screen (works on most terminals)
            print("\033[2J\033[H")
            
            print(f"🕒 {datetime.now().strftime('%H:%M:%S')} - Training Status")
            print("=" * 70)
            
            pods = get_training_pods()
            
            if not pods:
                print("❌ No training pods found")
                time.sleep(5)
                continue
            
            for pod in pods:
                print(f"\n📊 {pod['experiment'].upper()}")
                print(f"   Pod: {pod['name']}")
                print(f"   Status: {pod['status']} ({'✅' if pod['ready'] else '⏳'})")
                
                if pod['status'] == 'Running':
                    metrics = parse_training_logs(pod['name'])
                    
                    print(f"   Stage: {metrics['stage']}")
                    print(f"   Status: {metrics['status']}")
                    
                    if metrics['current_generation'] and metrics['total_generations']:
                        print(f"   Generation: {metrics['current_generation']}/{metrics['total_generations']}")
                    
                    if metrics['workers']:
                        print(f"   Workers: {len(metrics['workers'])} active")
                        for worker in sorted(metrics['workers'], key=lambda w: w['id']):
                            step_info = f"Step {worker['step']}" if worker.get('step') else "Starting"
                            loss_info = f"Loss {worker['loss']:.4f}" if worker.get('loss') else ""
                            print(f"     Worker {worker['id']}: {step_info} {loss_info}")
                    
                    if metrics['latest_loss']:
                        print(f"   Latest Loss: {metrics['latest_loss']:.4f}")
                        
                        # Show progress bar if we have step info
                        if metrics['current_step'] and metrics['workers']:
                            # Estimate total steps (this is a rough estimate)
                            estimated_total = 60  # Based on our configs
                            progress = min(metrics['current_step'] / estimated_total, 1.0)
                            bar_length = 30
                            filled = int(bar_length * progress)
                            bar = "█" * filled + "░" * (bar_length - filled)
                            print(f"   Progress: [{bar}] {progress*100:.1f}%")
            
            print(f"\n🔧 Available Dashboards:")
            print(f"   Grafana: http://<gpu-host>:30301")
            print(f"   Prometheus: http://<gpu-host>:30090")
            print(f"   MLFlow: http://<gpu-host>:30500 (may be down)")
            
            print(f"\n⌨️  Press Ctrl+C to exit")
            
            time.sleep(3)
            
        except KeyboardInterrupt:
            print("\n\n👋 Monitoring stopped")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            time.sleep(5)

if __name__ == "__main__":
    display_training_status()