"""
SEDD Training Metrics Instrumentation

This module provides comprehensive Prometheus metrics for SEDD training monitoring.
Integrates with the custom Grafana dashboards for real-time training visualization.
"""

import time
import psutil
import threading
from typing import Dict, Optional, Any
from prometheus_client import Counter, Gauge, Histogram, Info, start_http_server
import torch
import ray
from pathlib import Path
import json
import os

class SEDDMetrics:
    """Prometheus metrics collector for SEDD training"""
    
    def __init__(self, 
                 metrics_port: int = 8000,
                 update_interval: int = 10,
                 auto_start: bool = True):
        """Initialize SEDD metrics collector
        
        Args:
            metrics_port: Port to expose Prometheus metrics
            update_interval: How often to update system metrics (seconds)
            auto_start: Whether to automatically start the metrics server
        """
        self.metrics_port = metrics_port
        self.update_interval = update_interval
        self._monitoring_thread = None
        self._shutdown_event = threading.Event()
        
        # Initialize Prometheus metrics
        self._init_training_metrics()
        self._init_performance_metrics()
        self._init_system_metrics()
        self._init_mercury_metrics()
        self._init_experiment_metrics()
        
        if auto_start:
            self.start_metrics_server()
    
    def _init_training_metrics(self):
        """Initialize training progress metrics"""
        self.training_epoch = Gauge('sedd_training_epoch', 'Current training epoch')
        self.training_step = Gauge('sedd_training_step', 'Current training step')
        self.training_progress_percent = Gauge('sedd_training_progress_percent', 'Training progress percentage')
        
        # Loss metrics
        self.training_loss = Gauge('sedd_training_loss', 'Training loss')
        self.validation_loss = Gauge('sedd_validation_loss', 'Validation loss')
        self.score_entropy_loss = Gauge('sedd_score_entropy_loss', 'Score entropy loss')
        self.kl_divergence = Gauge('sedd_kl_divergence', 'KL divergence')
        
        # Model performance metrics
        self.perplexity = Gauge('sedd_perplexity', 'Model perplexity')
        self.bleu_score = Gauge('sedd_bleu_score', 'BLEU score')
        self.mauve_score = Gauge('sedd_mauve_score', 'MAUVE score')
        self.generation_quality = Gauge('sedd_generation_quality', 'Generation quality score')
        
        # Training status
        self.training_status = Info('sedd_training_status', 'Current training status')
        
    def _init_performance_metrics(self):
        """Initialize performance metrics"""
        self.tokens_per_second = Gauge('sedd_tokens_per_second', 'Training tokens per second')
        self.samples_per_second = Gauge('sedd_samples_per_second', 'Training samples per second')
        self.steps_per_second = Gauge('sedd_steps_per_second', 'Training steps per second')
        
        # GPU metrics
        self.gpu_utilization_percent = Gauge('sedd_gpu_utilization_percent', 'GPU utilization percentage')
        self.gpu_memory_used_bytes = Gauge('sedd_gpu_memory_used_bytes', 'GPU memory used in bytes')
        self.cpu_memory_used_bytes = Gauge('sedd_cpu_memory_used_bytes', 'CPU memory used in bytes')
        
        # Model memory metrics
        self.model_memory_footprint_bytes = Gauge('sedd_model_memory_footprint_bytes', 'Model memory footprint in bytes')
        self.gradient_memory_bytes = Gauge('sedd_gradient_memory_bytes', 'Gradient memory usage in bytes')
        
    def _init_system_metrics(self):
        """Initialize system resource metrics"""
        self.cpu_usage_percent = Gauge('sedd_cpu_usage_percent', 'CPU usage percentage')
        self.memory_usage_percent = Gauge('sedd_memory_usage_percent', 'Memory usage percentage')
        self.disk_usage_percent = Gauge('sedd_disk_usage_percent', 'Disk usage percentage')
        
    def _init_mercury_metrics(self):
        """Initialize Mercury-specific performance metrics"""
        self.mercury_generation_tokens_per_second = Gauge('mercury_generation_tokens_per_second', 'Mercury generation rate in tokens per second')
        self.mercury_parallel_generation_efficiency = Gauge('mercury_parallel_generation_efficiency', 'Parallel generation efficiency percentage')
        self.mercury_coarse_to_fine_ratio = Gauge('mercury_coarse_to_fine_ratio', 'Coarse-to-fine generation ratio')
        self.mercury_inference_latency_ms = Gauge('mercury_inference_latency_ms', 'Inference latency in milliseconds')
        
    def _init_experiment_metrics(self):
        """Initialize experiment tracking metrics"""
        self.experiment_id = Info('sedd_experiment_id', 'Current experiment ID')
        self.run_id = Info('sedd_run_id', 'Current run ID')
        self.model_version = Info('sedd_model_version', 'Model version')
        
    def start_metrics_server(self):
        """Start the Prometheus metrics server"""
        try:
            start_http_server(self.metrics_port)
            print(f"✅ Prometheus metrics server started on port {self.metrics_port}")
            
            # Start background monitoring thread
            self._monitoring_thread = threading.Thread(target=self._monitor_system_metrics)
            self._monitoring_thread.daemon = True
            self._monitoring_thread.start()
            
        except Exception as e:
            print(f"❌ Failed to start metrics server: {e}")
    
    def _monitor_system_metrics(self):
        """Background thread to monitor system metrics"""
        while not self._shutdown_event.is_set():
            try:
                # CPU usage
                cpu_percent = psutil.cpu_percent(interval=1)
                self.cpu_usage_percent.set(cpu_percent)
                
                # Memory usage
                memory = psutil.virtual_memory()
                self.memory_usage_percent.set(memory.percent)
                
                # Disk usage
                disk = psutil.disk_usage('/')
                disk_percent = (disk.used / disk.total) * 100
                self.disk_usage_percent.set(disk_percent)
                
                # GPU metrics if available
                if torch.cuda.is_available():
                    for gpu_id in range(torch.cuda.device_count()):
                        gpu_memory = torch.cuda.memory_stats(gpu_id)
                        allocated_bytes = gpu_memory.get('allocated_bytes.all.current', 0)
                        self.gpu_memory_used_bytes.set(allocated_bytes)
                        
                        # GPU utilization (simplified)
                        gpu_util = torch.cuda.utilization(gpu_id) if hasattr(torch.cuda, 'utilization') else 0
                        self.gpu_utilization_percent.set(gpu_util)
                
                # Ray cluster metrics if available
                if ray.is_initialized():
                    try:
                        cluster_resources = ray.cluster_resources()
                        # Extract useful metrics from Ray cluster
                        # This is a simplified version - in practice you'd want more detailed metrics
                        
                    except Exception as e:
                        print(f"Warning: Could not get Ray cluster metrics: {e}")
                
                time.sleep(self.update_interval)
                
            except Exception as e:
                print(f"Error in system metrics monitoring: {e}")
                time.sleep(self.update_interval)
    
    def update_training_progress(self, 
                               epoch: int, 
                               step: int, 
                               total_steps: int,
                               progress_percent: float = None):
        """Update training progress metrics"""
        self.training_epoch.set(epoch)
        self.training_step.set(step)
        
        if progress_percent is None:
            progress_percent = (step / total_steps) * 100 if total_steps > 0 else 0
        
        self.training_progress_percent.set(progress_percent)
        
    def update_loss_metrics(self, 
                           training_loss: float = None,
                           validation_loss: float = None,
                           score_entropy_loss: float = None,
                           kl_divergence: float = None):
        """Update loss metrics"""
        if training_loss is not None:
            self.training_loss.set(training_loss)
        if validation_loss is not None:
            self.validation_loss.set(validation_loss)
        if score_entropy_loss is not None:
            self.score_entropy_loss.set(score_entropy_loss)
        if kl_divergence is not None:
            self.kl_divergence.set(kl_divergence)
    
    def update_performance_metrics(self,
                                 perplexity: float = None,
                                 bleu_score: float = None,
                                 mauve_score: float = None,
                                 generation_quality: float = None):
        """Update model performance metrics"""
        if perplexity is not None:
            self.perplexity.set(perplexity)
        if bleu_score is not None:
            self.bleu_score.set(bleu_score)
        if mauve_score is not None:
            self.mauve_score.set(mauve_score)
        if generation_quality is not None:
            self.generation_quality.set(generation_quality)
    
    def update_speed_metrics(self,
                           tokens_per_second: float = None,
                           samples_per_second: float = None,
                           steps_per_second: float = None):
        """Update training speed metrics"""
        if tokens_per_second is not None:
            self.tokens_per_second.set(tokens_per_second)
        if samples_per_second is not None:
            self.samples_per_second.set(samples_per_second)
        if steps_per_second is not None:
            self.steps_per_second.set(steps_per_second)
    
    def update_mercury_metrics(self,
                             generation_tokens_per_second: float = None,
                             parallel_efficiency: float = None,
                             coarse_to_fine_ratio: float = None,
                             inference_latency_ms: float = None):
        """Update Mercury-specific performance metrics"""
        if generation_tokens_per_second is not None:
            self.mercury_generation_tokens_per_second.set(generation_tokens_per_second)
        if parallel_efficiency is not None:
            self.mercury_parallel_generation_efficiency.set(parallel_efficiency)
        if coarse_to_fine_ratio is not None:
            self.mercury_coarse_to_fine_ratio.set(coarse_to_fine_ratio)
        if inference_latency_ms is not None:
            self.mercury_inference_latency_ms.set(inference_latency_ms)
    
    def update_experiment_info(self,
                             experiment_id: str = None,
                             run_id: str = None,
                             model_version: str = None):
        """Update experiment tracking information"""
        if experiment_id is not None:
            self.experiment_id.info({'experiment_id': experiment_id})
        if run_id is not None:
            self.run_id.info({'run_id': run_id})
        if model_version is not None:
            self.model_version.info({'model_version': model_version})
    
    def update_training_status(self, status: str):
        """Update training status"""
        self.training_status.info({'status': status})
    
    def record_model_memory(self, model):
        """Record model memory usage"""
        if hasattr(model, 'named_parameters'):
            total_params = sum(p.numel() for p in model.parameters())
            param_memory = sum(p.numel() * p.element_size() for p in model.parameters())
            
            self.model_memory_footprint_bytes.set(param_memory)
            
            # Gradient memory (if available)
            grad_memory = 0
            for p in model.parameters():
                if p.grad is not None:
                    grad_memory += p.grad.numel() * p.grad.element_size()
            
            self.gradient_memory_bytes.set(grad_memory)
    
    def shutdown(self):
        """Shutdown the metrics collector"""
        self._shutdown_event.set()
        if self._monitoring_thread:
            self._monitoring_thread.join()
        print("✅ SEDD metrics collector shutdown")


# Context manager for easy use
class SEDDMetricsContext:
    """Context manager for SEDD metrics collection"""
    
    def __init__(self, **kwargs):
        self.metrics = SEDDMetrics(**kwargs)
        self.start_time = None
        
    def __enter__(self):
        self.start_time = time.time()
        self.metrics.update_training_status("training_started")
        return self.metrics
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self.metrics.update_training_status("training_completed")
        else:
            self.metrics.update_training_status("training_failed")
        
        self.metrics.shutdown()


# Convenience function for quick setup
def setup_sedd_metrics(metrics_port: int = 8000, 
                      experiment_id: str = None,
                      run_id: str = None,
                      model_version: str = None) -> SEDDMetrics:
    """Quick setup for SEDD metrics collection"""
    metrics = SEDDMetrics(metrics_port=metrics_port)
    
    if experiment_id or run_id or model_version:
        metrics.update_experiment_info(
            experiment_id=experiment_id,
            run_id=run_id,
            model_version=model_version
        )
    
    return metrics


# Example usage
if __name__ == "__main__":
    # Example of how to use the metrics collector
    with SEDDMetricsContext(metrics_port=8000) as metrics:
        # Simulate training
        for epoch in range(5):
            for step in range(100):
                # Update progress
                metrics.update_training_progress(epoch, step, 100)
                
                # Update loss (simulated)
                import random
                training_loss = 2.0 - (epoch * 0.1) + random.uniform(-0.1, 0.1)
                metrics.update_loss_metrics(training_loss=training_loss)
                
                # Update performance metrics
                perplexity = 15.0 - (epoch * 1.0) + random.uniform(-0.5, 0.5)
                metrics.update_performance_metrics(perplexity=perplexity)
                
                time.sleep(0.1)  # Simulate training time
        
        print("Training simulation completed!")