#!/usr/bin/env python3
"""
MLflow to Prometheus Bridge
Fetches training metrics from MLflow and exposes them as Prometheus metrics
"""

import time
import logging
import os
import requests
import json
from prometheus_client import start_http_server, Gauge, Counter, Info
from typing import Dict, Any, Optional
import argparse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class MLflowPrometheusExporter:
    """Exports MLflow metrics to Prometheus"""
    
    def __init__(self, mlflow_url: str, experiment_name: str = None, poll_interval: int = 30):
        self.mlflow_url = mlflow_url.rstrip('/')
        self.experiment_name = experiment_name  # Optional - if None, track all experiments
        self.poll_interval = poll_interval
        
        # Prometheus metrics
        self.metrics = {
            # Loss metrics
            'train_loss': Gauge('mlflow_train_loss', 'Training loss from MLflow'),
            'val_loss': Gauge('mlflow_val_loss', 'Validation loss from MLflow'),
            'ce_loss': Gauge('mlflow_ce_loss', 'Cross-entropy loss from MLflow'),
            'entropy_loss': Gauge('mlflow_entropy_loss', 'Entropy loss from MLflow'),
            'score_entropy_loss': Gauge('mlflow_score_entropy_loss', 'Score entropy loss from MLflow'),
            'kl_divergence': Gauge('mlflow_kl_divergence', 'KL divergence from MLflow'),
            
            # Model quality metrics
            'perplexity': Gauge('mlflow_perplexity', 'Model perplexity from MLflow'),
            'val_perplexity': Gauge('mlflow_val_perplexity', 'Validation perplexity from MLflow'),
            'mauve_score': Gauge('mlflow_mauve_score', 'MAUVE score from MLflow'),
            'bleu_score': Gauge('mlflow_bleu_score', 'BLEU score from MLflow'),
            'distinct_1': Gauge('mlflow_distinct_1', 'Distinct-1 metric from MLflow'),
            
            # Training progress
            'learning_rate': Gauge('mlflow_learning_rate', 'Learning rate from MLflow'),
            'training_step': Gauge('mlflow_training_step', 'Current training step from MLflow'),
            'epoch': Gauge('mlflow_epoch', 'Current epoch from MLflow'),
            'total_steps': Gauge('mlflow_total_steps', 'Total training steps from MLflow'),
            
            # Performance metrics
            'batch_time_ms': Gauge('mlflow_batch_time_ms', 'Batch processing time in ms'),
            'tokens_processed': Gauge('mlflow_tokens_processed', 'Total tokens processed'),
            'samples_processed': Gauge('mlflow_samples_processed', 'Total samples processed'),
            
            # GPU metrics
            'gpu_memory_used': Gauge('mlflow_gpu_memory_used', 'GPU memory used (GB) from MLflow'),
            'gpu_memory_reserved': Gauge('mlflow_gpu_memory_reserved', 'GPU memory reserved (GB) from MLflow'),
            'gpu_utilization': Gauge('mlflow_gpu_utilization', 'GPU utilization percentage'),
            
            # Memory bank metrics (Mnemosyne specific)
            'memory_bank_utilization': Gauge('mlflow_memory_bank_utilization', 'Memory bank utilization %'),
            'surprise_threshold': Gauge('mlflow_surprise_threshold', 'Current surprise threshold'),
            'memory_stores': Gauge('mlflow_memory_stores', 'Total memory store operations'),
            
            # Gradient metrics
            'grad_norm': Gauge('mlflow_grad_norm', 'Gradient norm from MLflow', ['experiment_name', 'run_id']),
            'grad_clip_ratio': Gauge('mlflow_grad_clip_ratio', 'Gradient clipping ratio', ['experiment_name', 'run_id']),
            
            # System metrics
            'training_active': Gauge('mlflow_training_active', 'Whether training is currently active', ['experiment_name']),
            'metrics_updated': Counter('mlflow_metrics_updated_total', 'Total number of metric updates'),
            'last_update': Gauge('mlflow_last_update_timestamp', 'Timestamp of last successful metric update'),
            'last_checkpoint_time': Gauge('mlflow_last_checkpoint_time', 'Unix timestamp of last checkpoint', ['experiment_name', 'run_id'])
        }
        
        # Create labeled versions of key metrics for multi-experiment tracking
        self.labeled_metrics = {
            'train_loss': Gauge('mlflow_train_loss_labeled', 'Training loss', ['experiment_name', 'run_id']),
            'val_loss': Gauge('mlflow_val_loss_labeled', 'Validation loss', ['experiment_name', 'run_id']),
            'perplexity': Gauge('mlflow_perplexity_labeled', 'Perplexity', ['experiment_name', 'run_id']),
            'epoch': Gauge('mlflow_epoch_labeled', 'Current epoch', ['experiment_name', 'run_id']),
            'learning_rate': Gauge('mlflow_learning_rate_labeled', 'Learning rate', ['experiment_name', 'run_id'])
        }
        
        # Info metrics
        self.info_metrics = {
            'experiment_info': Info('mlflow_experiment_info', 'MLflow experiment information'),
            'run_info': Info('mlflow_run_info', 'MLflow run information')
        }
        
        # Track last known values
        self.last_values = {}
        
        logger.info(f"Initialized MLflow exporter for {mlflow_url}")
    
    def get_experiments_by_ids(self, experiment_ids: list) -> list:
        """Get experiment details by IDs"""
        experiments = []
        try:
            response = requests.get(f"{self.mlflow_url}/api/2.0/mlflow/experiments/search", 
                                  params={"max_results": 100}, timeout=10)
            response.raise_for_status()
            
            all_exps = response.json().get('experiments', [])
            experiments = [exp for exp in all_exps if exp.get('experiment_id') in experiment_ids]
        except Exception as e:
            logger.error(f"Error getting experiment details: {e}")
        return experiments
    
    def get_active_experiments(self) -> list:
        """Get all experiments or specific one if name provided"""
        try:
            response = requests.get(f"{self.mlflow_url}/api/2.0/mlflow/experiments/search", 
                                  params={"max_results": 100}, timeout=10)
            response.raise_for_status()
            
            experiments = response.json().get('experiments', [])
            
            # If specific experiment name provided, filter
            if self.experiment_name:
                experiments = [exp for exp in experiments if exp.get('name') == self.experiment_name]
                if not experiments:
                    logger.warning(f"Experiment '{self.experiment_name}' not found")
            
            # Return experiment IDs
            return [exp.get('experiment_id') for exp in experiments if exp.get('experiment_id')]
            
        except Exception as e:
            logger.error(f"Error getting experiments: {e}")
            return []
    
    def get_all_active_runs(self, experiment_ids: list) -> list:
        """Get active runs from all specified experiments"""
        all_runs = []
        try:
            for exp_id in experiment_ids:
                response = requests.post(f"{self.mlflow_url}/api/2.0/mlflow/runs/search", 
                                       json={
                                           "experiment_ids": [exp_id],
                                           "filter": "attribute.status = 'RUNNING'",
                                           "max_results": 10
                                       }, timeout=10)
                response.raise_for_status()
                
                runs = response.json().get('runs', [])
                # Add experiment info to each run
                for run in runs:
                    run['experiment_id'] = exp_id
                all_runs.extend(runs)
            
            logger.info(f"Found {len(all_runs)} active runs across {len(experiment_ids)} experiments")
            return all_runs
            
        except Exception as e:
            logger.error(f"Error getting active runs: {e}")
            return []
    
    def get_run_metrics(self, run_id: str) -> Dict[str, Any]:
        """Get metrics for a specific run"""
        try:
            response = requests.get(f"{self.mlflow_url}/api/2.0/mlflow/runs/get", 
                                  params={"run_id": run_id}, timeout=10)
            response.raise_for_status()
            
            run_data = response.json().get('run', {})
            metrics = run_data.get('data', {}).get('metrics', {})
            
            # Convert metrics to latest values
            latest_metrics = {}
            for metric_name, metric_value in metrics.items():
                if isinstance(metric_value, dict):
                    latest_metrics[metric_name] = metric_value.get('value', 0)
                else:
                    latest_metrics[metric_name] = metric_value
            
            return latest_metrics
            
        except Exception as e:
            logger.error(f"Error getting run metrics for {run_id}: {e}")
            return {}
    
    def update_prometheus_metrics(self, metrics: Dict[str, Any], run_info: Dict[str, Any]):
        """Update Prometheus metrics with MLflow data"""
        try:
            # Update gauge metrics - map all possible MLflow metric names
            metric_mappings = {
                # Loss metrics
                'train_loss': ['train_loss', 'loss', 'training_loss'],
                'val_loss': ['val_loss', 'validation_loss', 'eval_loss'],
                'ce_loss': ['ce_loss', 'cross_entropy_loss'], 
                'entropy_loss': ['entropy_loss', 'entropy_regularization'],
                'score_entropy_loss': ['score_entropy_loss', 'sedd_loss'],
                'kl_divergence': ['kl_divergence', 'kl_div'],
                
                # Model quality
                'perplexity': ['perplexity', 'train_perplexity'],
                'val_perplexity': ['val_perplexity', 'validation_perplexity'],
                'mauve_score': ['mauve_score', 'mauve'],
                'bleu_score': ['bleu_score', 'bleu'],
                'distinct_1': ['distinct_1', 'distinct1'],
                
                # Training progress
                'learning_rate': ['learning_rate', 'lr'],
                'epoch': ['epoch', 'current_epoch'],
                'total_steps': ['total_steps', 'max_steps'],
                
                # Performance metrics
                'batch_time_ms': ['batch_time_ms', 'batch_time', 'step_time_ms'],
                'tokens_processed': ['tokens_processed', 'total_tokens'],
                'samples_processed': ['samples_processed', 'total_samples'],
                
                # GPU metrics
                'gpu_memory_used': ['gpu_memory_used', 'gpu_memory_gb', 'gpu_mem_used'],
                'gpu_memory_reserved': ['gpu_memory_reserved', 'gpu_mem_reserved'],
                'gpu_utilization': ['gpu_utilization', 'gpu_util', 'gpu_usage'],
                
                # Memory bank metrics
                'memory_bank_utilization': ['memory_bank_utilization', 'memory_usage'],
                'surprise_threshold': ['surprise_threshold', 'surprise_thresh'],
                'memory_stores': ['memory_stores', 'memory_store_count'],
                
                # Gradient metrics
                'grad_norm': ['grad_norm', 'gradient_norm'],
                'grad_clip_ratio': ['grad_clip_ratio', 'gradient_clip_ratio'],
                
                # Checkpointing
                'last_checkpoint_time': ['last_checkpoint_time', 'checkpoint_timestamp']
            }
            
            updated_count = 0
            for prom_metric, mlflow_metric_names in metric_mappings.items():
                # Try each possible MLflow metric name
                for mlflow_name in mlflow_metric_names:
                    if mlflow_name in metrics:
                        value = float(metrics[mlflow_name])
                        self.metrics[prom_metric].set(value)
                        self.last_values[prom_metric] = value
                        updated_count += 1
                        logger.debug(f"Updated {prom_metric}: {value} (from {mlflow_name})")
                        break  # Found a match, move to next metric
            
            # Update training step if available
            if 'step' in metrics:
                self.metrics['training_step'].set(float(metrics['step']))
                updated_count += 1
            
            # Set training as active if we got metrics
            if updated_count > 0:
                self.metrics['training_active'].set(1)
                self.metrics['metrics_updated'].inc(updated_count)
                self.metrics['last_update'].set(time.time())
                
                # Update info metrics
                self.info_metrics['run_info'].info({
                    'run_id': run_info.get('run_id', 'unknown'),
                    'run_name': run_info.get('run_name', 'unknown'),
                    'status': run_info.get('status', 'unknown'),
                    'start_time': str(run_info.get('start_time', 'unknown'))
                })
                
                logger.info(f"Updated {updated_count} metrics from MLflow")
            else:
                self.metrics['training_active'].set(0)
                logger.debug("No metrics updated")
            
        except Exception as e:
            logger.error(f"Error updating Prometheus metrics: {e}")
    
    def poll_mlflow(self):
        """Main polling loop"""
        logger.info("Starting MLflow polling loop...")
        logger.info(f"Tracking mode: {'specific experiment: ' + self.experiment_name if self.experiment_name else 'all experiments'}")
        
        while True:
            try:
                # Get experiments to track
                experiment_ids = self.get_active_experiments()
                if not experiment_ids:
                    logger.warning("No experiments found, waiting...")
                    time.sleep(self.poll_interval)
                    continue
                
                # Get active runs from all experiments
                active_runs = self.get_all_active_runs(experiment_ids)
                if not active_runs:
                    logger.info("No active runs found across all experiments")
                    self.metrics['training_active'].set(0)
                    time.sleep(self.poll_interval)
                    continue
                
                # Process all active runs (you might want to aggregate or track separately)
                # For now, we'll update with the most recent run's metrics
                latest_run = active_runs[0]  # Most recent first
                run_id = latest_run.get('info', {}).get('run_id')
                
                if run_id:
                    # Get metrics for this run
                    run_metrics = self.get_run_metrics(run_id)
                    
                    if run_metrics:
                        # Add experiment name to run info if available
                        run_info = latest_run.get('info', {})
                        exp_id = latest_run.get('experiment_id')
                        if exp_id:
                            # Get experiment name
                            for exp in self.get_experiments_by_ids([exp_id]):
                                run_info['experiment_name'] = exp.get('name', 'unknown')
                                break
                        
                        self.update_prometheus_metrics(run_metrics, run_info)
                    else:
                        logger.debug("No metrics found for current run")
                
                # Update experiment info with aggregated data
                self.info_metrics['experiment_info'].info({
                    'tracking_mode': 'all' if not self.experiment_name else 'specific',
                    'experiment_filter': self.experiment_name or 'none',
                    'active_experiments': str(len(experiment_ids)),
                    'total_active_runs': str(len(active_runs))
                })
                
                # Log summary
                logger.info(f"Tracking {len(active_runs)} active runs across {len(experiment_ids)} experiments")
                
            except Exception as e:
                logger.error(f"Error in polling loop: {e}")
                self.metrics['training_active'].set(0)
            
            time.sleep(self.poll_interval)

def main():
    parser = argparse.ArgumentParser(description='MLflow to Prometheus Bridge')
    parser.add_argument('--mlflow-url', default='http://localhost:5000', 
                       help='MLflow server URL')
    parser.add_argument('--experiment-name', default=None,
                       help='MLflow experiment name to monitor (optional - if not specified, tracks all experiments)')
    parser.add_argument('--port', type=int, default=8000,
                       help='Prometheus metrics port')
    parser.add_argument('--poll-interval', type=int, default=30,
                       help='Polling interval in seconds')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Start Prometheus metrics server
    start_http_server(args.port)
    logger.info(f"Started Prometheus metrics server on port {args.port}")
    
    # Start MLflow exporter
    exporter = MLflowPrometheusExporter(
        mlflow_url=args.mlflow_url,
        experiment_name=args.experiment_name,
        poll_interval=args.poll_interval
    )
    
    try:
        exporter.poll_mlflow()
    except KeyboardInterrupt:
        logger.info("Shutting down...")

if __name__ == "__main__":
    main()