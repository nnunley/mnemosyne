#!/usr/bin/env python3
"""
Real-time training monitoring with metrics dashboard.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import pandas as pd
    import ray
    from rich.console import Console
    from rich.layout import Layout
    from rich.live import Live
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich.table import Table
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install ray pandas matplotlib rich")
    sys.exit(1)


class TrainingMonitor:
    def __init__(self, ray_address="ray://<gpu-host>:10001", experiment_name=None):
        self.ray_address = ray_address
        self.experiment_name = experiment_name
        self.console = Console()
        self.metrics_history = []

        # Connect to Ray
        ray.init(address=ray_address)

    def get_cluster_resources(self):
        """Get Ray cluster resource information."""
        resources = ray.cluster_resources()
        available = ray.available_resources()

        return {
            "total_cpus": resources.get("CPU", 0),
            "total_gpus": resources.get("GPU", 0),
            "total_memory_gb": resources.get("memory", 0) / 1e9,
            "available_cpus": available.get("CPU", 0),
            "available_gpus": available.get("GPU", 0),
            "available_memory_gb": available.get("memory", 0) / 1e9,
        }

    def get_gpu_stats(self):
        """Get GPU statistics from the workstation."""
        try:
            cmd = [
                "ssh",
                "<user>@<gpu-host>",
                "nvidia-smi",
                "--query-gpu=index,name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw",
                "--format=csv,noheader,nounits",
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)

            if result.returncode != 0:
                return []

            gpus = []
            for line in result.stdout.strip().split("\n"):
                parts = line.split(", ")
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "temperature": float(parts[2]),
                        "utilization": float(parts[3]),
                        "memory_used_mb": float(parts[4]),
                        "memory_total_mb": float(parts[5]),
                        "power_draw_w": float(parts[6]) if parts[6] != "[N/A]" else 0,
                    }
                )
            return gpus
        except Exception as e:
            return []

    def get_s3_stats(self):
        """Get S3 storage statistics."""
        try:
            import boto3

            s3 = boto3.client(
                "s3",
                endpoint_url="http://as6604t-b9cb:9000",
                aws_access_key_id="<MINIO_KEY>",
                aws_secret_access_key="<MINIO_KEY>",
            )

            stats = {}
            for bucket in ["datasets", "checkpoints", "models"]:
                try:
                    response = s3.list_objects_v2(Bucket=f"sedd-{bucket}")
                    total_size = sum(obj["Size"] for obj in response.get("Contents", []))
                    total_objects = response.get("KeyCount", 0)
                    stats[bucket] = {"size_gb": total_size / 1e9, "objects": total_objects}
                except:
                    stats[bucket] = {"size_gb": 0, "objects": 0}

            return stats
        except:
            return {}

    def create_dashboard(self):
        """Create a rich dashboard layout."""
        layout = Layout()

        # Header
        header = Panel(
            f"[bold blue]SEDD Training Monitor[/bold blue]\n"
            f"Experiment: {self.experiment_name or 'N/A'}\n"
            f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            style="bold white on blue",
        )

        # Cluster resources
        resources = self.get_cluster_resources()
        cluster_table = Table(title="Ray Cluster Resources")
        cluster_table.add_column("Resource", style="cyan")
        cluster_table.add_column("Total", style="green")
        cluster_table.add_column("Available", style="yellow")
        cluster_table.add_column("Used", style="red")

        cluster_table.add_row(
            "CPUs",
            f"{resources['total_cpus']:.0f}",
            f"{resources['available_cpus']:.0f}",
            f"{resources['total_cpus'] - resources['available_cpus']:.0f}",
        )
        cluster_table.add_row(
            "GPUs",
            f"{resources['total_gpus']:.0f}",
            f"{resources['available_gpus']:.0f}",
            f"{resources['total_gpus'] - resources['available_gpus']:.0f}",
        )
        cluster_table.add_row(
            "Memory (GB)",
            f"{resources['total_memory_gb']:.1f}",
            f"{resources['available_memory_gb']:.1f}",
            f"{resources['total_memory_gb'] - resources['available_memory_gb']:.1f}",
        )

        # GPU stats
        gpu_stats = self.get_gpu_stats()
        gpu_table = Table(title="GPU Status")
        gpu_table.add_column("GPU", style="cyan")
        gpu_table.add_column("Name", style="white")
        gpu_table.add_column("Temp", style="yellow")
        gpu_table.add_column("Util", style="green")
        gpu_table.add_column("Memory", style="blue")
        gpu_table.add_column("Power", style="red")

        for gpu in gpu_stats:
            gpu_table.add_row(
                f"GPU {gpu['index']}",
                gpu["name"],
                f"{gpu['temperature']}°C",
                f"{gpu['utilization']}%",
                f"{gpu['memory_used_mb']:.0f}/{gpu['memory_total_mb']:.0f}MB",
                f"{gpu['power_draw_w']:.0f}W",
            )

        # S3 storage
        s3_stats = self.get_s3_stats()
        storage_table = Table(title="S3 Storage")
        storage_table.add_column("Bucket", style="cyan")
        storage_table.add_column("Size (GB)", style="green")
        storage_table.add_column("Objects", style="yellow")

        for bucket, stats in s3_stats.items():
            storage_table.add_row(bucket, f"{stats['size_gb']:.2f}", f"{stats['objects']}")

        # Training metrics (placeholder - would get from Ray in real implementation)
        metrics_table = Table(title="Training Metrics")
        metrics_table.add_column("Metric", style="cyan")
        metrics_table.add_column("Value", style="green")

        if self.metrics_history:
            latest = self.metrics_history[-1]
            for key, value in latest.items():
                if isinstance(value, float):
                    metrics_table.add_row(key, f"{value:.4f}")
                else:
                    metrics_table.add_row(key, str(value))

        # Combine into layout
        layout.split_column(
            Layout(header, size=5),
            Layout(name="main").split_row(
                Layout(name="left").split_column(
                    Layout(cluster_table),
                    Layout(storage_table),
                ),
                Layout(name="right").split_column(
                    Layout(gpu_table),
                    Layout(metrics_table),
                ),
            ),
        )

        return layout

    def save_metrics_plot(self, output_dir="./logs"):
        """Save training metrics as plots."""
        if not self.metrics_history:
            return

        df = pd.DataFrame(self.metrics_history)

        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f'Training Metrics - {self.experiment_name or "SEDD"}')

        # Loss plot
        if "loss" in df.columns:
            axes[0, 0].plot(df.index, df["loss"])
            axes[0, 0].set_title("Training Loss")
            axes[0, 0].set_xlabel("Steps")
            axes[0, 0].set_ylabel("Loss")

        # Learning rate
        if "learning_rate" in df.columns:
            axes[0, 1].plot(df.index, df["learning_rate"])
            axes[0, 1].set_title("Learning Rate")
            axes[0, 1].set_xlabel("Steps")
            axes[0, 1].set_ylabel("LR")

        # GPU utilization
        if "gpu_util" in df.columns:
            axes[1, 0].plot(df.index, df["gpu_util"])
            axes[1, 0].set_title("GPU Utilization")
            axes[1, 0].set_xlabel("Steps")
            axes[1, 0].set_ylabel("Utilization %")

        # Memory usage
        if "memory_gb" in df.columns:
            axes[1, 1].plot(df.index, df["memory_gb"])
            axes[1, 1].set_title("Memory Usage")
            axes[1, 1].set_xlabel("Steps")
            axes[1, 1].set_ylabel("Memory (GB)")

        plt.tight_layout()

        # Save plot
        output_path = Path(output_dir) / f"metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(output_path)
        plt.close()

        return output_path

    def run_live_monitor(self, refresh_interval=5):
        """Run live monitoring dashboard."""
        with Live(self.create_dashboard(), refresh_per_second=1 / refresh_interval) as live:
            try:
                while True:
                    # Update dashboard
                    live.update(self.create_dashboard())

                    # Collect metrics (would get from Ray trials in real implementation)
                    current_metrics = {
                        "timestamp": datetime.now().isoformat(),
                        "gpu_util": sum(gpu["utilization"] for gpu in self.get_gpu_stats()) / 2,
                        "memory_gb": sum(gpu["memory_used_mb"] for gpu in self.get_gpu_stats())
                        / 1000,
                    }
                    self.metrics_history.append(current_metrics)

                    # Save metrics periodically
                    if len(self.metrics_history) % 60 == 0:  # Every 5 minutes
                        self.save_metrics_plot()

                    time.sleep(refresh_interval)

            except KeyboardInterrupt:
                self.console.print("\n[yellow]Monitoring stopped by user[/yellow]")

                # Save final metrics
                if self.metrics_history:
                    output_path = self.save_metrics_plot()
                    self.console.print(f"[green]Metrics saved to {output_path}[/green]")


def main():
    parser = argparse.ArgumentParser(description="Monitor SEDD Training")
    parser.add_argument("--ray-address", default="<gpu-host>:10001", help="Ray cluster address")
    parser.add_argument("--experiment", type=str, help="Experiment name to monitor")
    parser.add_argument("--refresh", type=int, default=5, help="Refresh interval in seconds")
    parser.add_argument("--output-dir", default="./logs", help="Directory to save metrics")

    args = parser.parse_args()

    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Start monitor
    monitor = TrainingMonitor(ray_address=args.ray_address, experiment_name=args.experiment)

    print(f"Starting training monitor...")
    print(f"Ray cluster: {args.ray_address}")
    print(f"Refresh interval: {args.refresh}s")
    print(f"Press Ctrl+C to stop")
    print()

    monitor.run_live_monitor(refresh_interval=args.refresh)


if __name__ == "__main__":
    main()
