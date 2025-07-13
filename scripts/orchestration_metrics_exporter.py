#!/usr/bin/env python3
"""
Orchestration Metrics Exporter

Exports metrics from MLflow and Aim tracking systems for Prometheus monitoring
of the code dataset orchestration pipeline.
"""

import json
import logging
import os
import time
import urllib.parse
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from typing import Any, Dict, List

import mlflow
import requests
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OrchestrationMetricsCollector:
    """Collects orchestration metrics from various sources."""

    def __init__(self):
        self.registry = CollectorRegistry()
        self._setup_metrics()

        # Configuration
        self.mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        self.aim_server = os.getenv("AIM_SERVER_URI", "aim://localhost:53800")
        self.update_interval = int(os.getenv("METRICS_UPDATE_INTERVAL", "30"))

        # Initialize tracking clients
        mlflow.set_tracking_uri(self.mlflow_uri)

    def _setup_metrics(self):
        """Setup Prometheus metrics."""
        # Processing metrics
        self.processed_files_total = Counter(
            "orchestration_processed_files_total",
            "Total number of files processed",
            ["source_type", "language"],
            registry=self.registry,
        )

        self.failed_files_total = Counter(
            "orchestration_failed_files_total",
            "Total number of files that failed processing",
            ["source_type", "reason"],
            registry=self.registry,
        )

        self.processed_size_mb = Gauge(
            "orchestration_processed_size_mb", "Total size processed in MB", registry=self.registry
        )

        self.processing_rate_mb_hour = Gauge(
            "orchestration_processing_rate_mb_hour",
            "Processing rate in MB per hour",
            registry=self.registry,
        )

        # Quality metrics
        self.avg_quality_score = Gauge(
            "orchestration_avg_quality_score",
            "Average quality score of processed files",
            registry=self.registry,
        )

        self.quality_score_distribution = Histogram(
            "orchestration_quality_score_distribution",
            "Distribution of quality scores",
            buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            registry=self.registry,
        )

        # Language distribution
        self.language_count = Gauge(
            "orchestration_language_count",
            "Number of files per language",
            ["language"],
            registry=self.registry,
        )

        # Source performance
        self.source_processing_rate = Gauge(
            "orchestration_source_processing_rate",
            "Processing rate per source type",
            ["source_type"],
            registry=self.registry,
        )

        # Chunk processing metrics
        self.chunk_status = Gauge(
            "orchestration_chunk_status",
            "Status of processing chunks (0=pending, 1=processing, 2=completed, 3=failed)",
            ["chunk_id", "source_type"],
            registry=self.registry,
        )

        # Ray cluster metrics
        self.ray_cluster_cpu_usage = Gauge(
            "ray_cluster_cpu_usage", "Ray cluster CPU usage percentage", registry=self.registry
        )

        self.ray_cluster_memory_usage = Gauge(
            "ray_cluster_memory_usage",
            "Ray cluster memory usage percentage",
            registry=self.registry,
        )

        self.ray_cluster_gpu_usage = Gauge(
            "ray_cluster_gpu_usage", "Ray cluster GPU usage percentage", registry=self.registry
        )

        # Storage metrics
        self.s3_upload_rate = Gauge(
            "orchestration_s3_upload_rate",
            "S3 upload rate in files per second",
            registry=self.registry,
        )

        self.s3_storage_used_gb = Gauge(
            "orchestration_s3_storage_used_gb",
            "Total S3 storage used in GB",
            registry=self.registry,
        )

        # Pipeline health metrics
        self.pipeline_health_score = Gauge(
            "orchestration_pipeline_health_score",
            "Overall pipeline health score (0-1)",
            registry=self.registry,
        )

        self.last_update_timestamp = Gauge(
            "orchestration_last_update_timestamp",
            "Timestamp of last metrics update",
            registry=self.registry,
        )

    def collect_mlflow_metrics(self) -> Dict[str, Any]:
        """Collect metrics from MLflow tracking."""
        try:
            # Get recent experiments
            experiments = mlflow.search_experiments(filter_string="name LIKE '%orchestration%'")

            metrics = {}

            for experiment in experiments:
                runs = mlflow.search_runs(
                    experiment_ids=[experiment.experiment_id],
                    filter_string="status = 'RUNNING' OR status = 'FINISHED'",
                    order_by=["start_time DESC"],
                    max_results=10,
                )

                if not runs.empty:
                    latest_run = runs.iloc[0]

                    # Extract metrics
                    for column in runs.columns:
                        if column.startswith("metrics."):
                            metric_name = column.replace("metrics.", "")
                            value = latest_run[column]
                            if not pd.isna(value):
                                metrics[metric_name] = value

            return metrics

        except Exception as e:
            logger.error(f"Failed to collect MLflow metrics: {e}")
            return {}

    def collect_aim_metrics(self) -> Dict[str, Any]:
        """Collect metrics from Aim tracking."""
        try:
            # Parse Aim server URL
            if self.aim_server.startswith("aim://"):
                server_url = self.aim_server.replace("aim://", "http://")
            else:
                server_url = self.aim_server

            # Query Aim API for recent runs
            response = requests.get(f"{server_url}/api/runs", timeout=10)

            if response.status_code == 200:
                runs_data = response.json()

                # Process runs data
                metrics = {}

                for run in runs_data.get("runs", []):
                    if "orchestration" in run.get("experiment", "").lower():
                        for metric_name, values in run.get("metrics", {}).items():
                            if values:
                                latest_value = values[-1].get("value", 0)
                                metrics[metric_name] = latest_value

                return metrics

        except Exception as e:
            logger.error(f"Failed to collect Aim metrics: {e}")
            return {}

        return {}

    def collect_ray_cluster_metrics(self) -> Dict[str, Any]:
        """Collect Ray cluster resource metrics."""
        try:
            import ray

            if not ray.is_initialized():
                # Try to connect to Ray cluster
                ray_address = os.getenv("RAY_ADDRESS", "ray://localhost:10001")
                ray.init(address=ray_address)

            # Get cluster resources
            cluster_resources = ray.cluster_resources()
            available_resources = ray.available_resources()

            metrics = {}

            # CPU usage
            total_cpu = cluster_resources.get("CPU", 0)
            available_cpu = available_resources.get("CPU", 0)
            if total_cpu > 0:
                metrics["cpu_usage_percent"] = (total_cpu - available_cpu) / total_cpu * 100

            # Memory usage
            total_memory = cluster_resources.get("memory", 0)
            available_memory = available_resources.get("memory", 0)
            if total_memory > 0:
                metrics["memory_usage_percent"] = (
                    (total_memory - available_memory) / total_memory * 100
                )

            # GPU usage
            total_gpu = cluster_resources.get("GPU", 0)
            available_gpu = available_resources.get("GPU", 0)
            if total_gpu > 0:
                metrics["gpu_usage_percent"] = (total_gpu - available_gpu) / total_gpu * 100

            return metrics

        except Exception as e:
            logger.error(f"Failed to collect Ray metrics: {e}")
            return {}

    def collect_s3_metrics(self) -> Dict[str, Any]:
        """Collect S3 storage metrics."""
        try:
            import boto3

            s3_client = boto3.client(
                "s3",
                endpoint_url=os.getenv("S3_ENDPOINT_URL", "http://localhost:8333"),
                aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID", "admin"),
                aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY", "admin_secret"),
            )

            bucket_name = "mnemosyne-data"
            prefix = "code-datasets"

            # List objects and calculate total size
            total_size_bytes = 0
            object_count = 0

            paginator = s3_client.get_paginator("list_objects_v2")
            pages = paginator.paginate(Bucket=bucket_name, Prefix=prefix)

            for page in pages:
                for obj in page.get("Contents", []):
                    total_size_bytes += obj["Size"]
                    object_count += 1

            metrics = {
                "storage_used_gb": total_size_bytes / (1024**3),
                "object_count": object_count,
            }

            return metrics

        except Exception as e:
            logger.error(f"Failed to collect S3 metrics: {e}")
            return {}

    def update_metrics(self):
        """Update all metrics from various sources."""
        logger.info("Updating orchestration metrics...")

        # Collect from all sources
        mlflow_metrics = self.collect_mlflow_metrics()
        aim_metrics = self.collect_aim_metrics()
        ray_metrics = self.collect_ray_cluster_metrics()
        s3_metrics = self.collect_s3_metrics()

        # Update Prometheus metrics

        # Processing metrics
        if "processed_files" in mlflow_metrics:
            self.processed_size_mb.set(mlflow_metrics.get("processed_size_mb", 0))
            self.processing_rate_mb_hour.set(mlflow_metrics.get("processing_rate_mb_per_hour", 0))

        # Quality metrics
        if "avg_quality_score" in mlflow_metrics:
            self.avg_quality_score.set(mlflow_metrics["avg_quality_score"])

        # Language distribution
        for key, value in mlflow_metrics.items():
            if key.startswith("language_count_"):
                language = key.replace("language_count_", "")
                self.language_count.labels(language=language).set(value)

        # Source processing rates
        for source in ["learnx", "rosetta", "multilingual"]:
            rate_key = f"{source}_processing_rate"
            if rate_key in mlflow_metrics:
                self.source_processing_rate.labels(source_type=source).set(mlflow_metrics[rate_key])

        # Ray cluster metrics
        if ray_metrics:
            self.ray_cluster_cpu_usage.set(ray_metrics.get("cpu_usage_percent", 0))
            self.ray_cluster_memory_usage.set(ray_metrics.get("memory_usage_percent", 0))
            self.ray_cluster_gpu_usage.set(ray_metrics.get("gpu_usage_percent", 0))

        # S3 metrics
        if s3_metrics:
            self.s3_storage_used_gb.set(s3_metrics.get("storage_used_gb", 0))

        # Calculate pipeline health score
        health_score = self._calculate_pipeline_health(mlflow_metrics, ray_metrics)
        self.pipeline_health_score.set(health_score)

        # Update timestamp
        self.last_update_timestamp.set(time.time())

        logger.info(f"Metrics updated successfully. Health score: {health_score:.3f}")

    def _calculate_pipeline_health(self, mlflow_metrics: Dict, ray_metrics: Dict) -> float:
        """Calculate overall pipeline health score."""
        health_factors = []

        # Processing rate health (higher is better)
        processing_rate = mlflow_metrics.get("processing_rate_mb_per_hour", 0)
        if processing_rate > 0:
            # Normalize to 0-1 (assume 1000 MB/hour is excellent)
            rate_health = min(1.0, processing_rate / 1000)
            health_factors.append(rate_health)

        # Quality score health
        quality_score = mlflow_metrics.get("avg_quality_score", 0)
        health_factors.append(quality_score)

        # Resource utilization health (moderate utilization is best)
        cpu_usage = ray_metrics.get("cpu_usage_percent", 0) / 100
        if cpu_usage > 0:
            # Ideal usage is around 70-80%
            if cpu_usage < 0.7:
                cpu_health = cpu_usage / 0.7
            elif cpu_usage <= 0.9:
                cpu_health = 1.0
            else:
                cpu_health = max(0.5, 1.0 - (cpu_usage - 0.9) * 5)
            health_factors.append(cpu_health)

        # Overall health is average of all factors
        return sum(health_factors) / len(health_factors) if health_factors else 0.0

    def get_metrics(self) -> str:
        """Get metrics in Prometheus format."""
        return generate_latest(self.registry).decode("utf-8")


class MetricsHandler(BaseHTTPRequestHandler):
    """HTTP handler for metrics endpoint."""

    def __init__(self, collector: OrchestrationMetricsCollector):
        self.collector = collector
        super().__init__()

    def do_GET(self):
        if self.path == "/metrics":
            self.send_response(200)
            self.send_header("Content-Type", CONTENT_TYPE_LATEST)
            self.end_headers()
            metrics = self.collector.get_metrics()
            self.wfile.write(metrics.encode("utf-8"))

        elif self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            health_data = {
                "status": "healthy",
                "timestamp": datetime.now().isoformat(),
                "last_update": time.time(),
            }
            self.wfile.write(json.dumps(health_data).encode("utf-8"))

        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        # Suppress default logging
        pass


class MetricsServer:
    """HTTP server for exposing metrics."""

    def __init__(self, port: int = 8080):
        self.port = port
        self.collector = OrchestrationMetricsCollector()
        self.server = None
        self.update_thread = None
        self.running = False

    def start(self):
        """Start the metrics server."""
        logger.info(f"Starting metrics server on port {self.port}")

        # Create custom handler with collector
        def handler(*args, **kwargs):
            MetricsHandler.__init__(args[2], self.collector)
            MetricsHandler.do_GET(args[2])

        # Start HTTP server
        self.server = HTTPServer(("0.0.0.0", self.port), lambda *args: handler)

        # Start update thread
        self.running = True
        self.update_thread = Thread(target=self._update_loop, daemon=True)
        self.update_thread.start()

        logger.info("Metrics server started successfully")

        try:
            self.server.serve_forever()
        except KeyboardInterrupt:
            logger.info("Shutting down metrics server")
            self.stop()

    def stop(self):
        """Stop the metrics server."""
        self.running = False
        if self.server:
            self.server.shutdown()
        if self.update_thread:
            self.update_thread.join()

    def _update_loop(self):
        """Background thread for updating metrics."""
        while self.running:
            try:
                self.collector.update_metrics()
            except Exception as e:
                logger.error(f"Error updating metrics: {e}")

            time.sleep(self.collector.update_interval)


def main():
    """Main entry point."""
    port = int(os.getenv("METRICS_PORT", "8080"))

    # Add pandas import with fallback
    try:
        import pandas as pd

        globals()["pd"] = pd
    except ImportError:
        logger.warning("pandas not available, some MLflow metrics may not work")
        globals()["pd"] = None

    server = MetricsServer(port)

    try:
        server.start()
    except KeyboardInterrupt:
        logger.info("Received interrupt signal")
    finally:
        server.stop()


if __name__ == "__main__":
    main()
