#!/usr/bin/env python3
"""
Quick check of training status
"""

from datetime import datetime

import mlflow
from mlflow.tracking import MlflowClient

# Configuration
MLFLOW_URI = "http://<gpu-host>:30500"


def check_status():
    client = MlflowClient(tracking_uri=MLFLOW_URI)

    print("🔍 Training Status Check")
    print("=" * 50)

    # List all experiments
    experiments = client.search_experiments()

    for exp in experiments:
        if exp.lifecycle_stage != "active":
            continue

        runs = client.search_runs(
            experiment_ids=[exp.experiment_id], order_by=["start_time DESC"], max_results=5
        )

        if runs:
            print(f"\n📁 {exp.name}")
            for run in runs:
                duration = "Running" if run.info.status == "RUNNING" else "Complete"
                metrics_str = ""

                # Get latest metrics
                if run.data.metrics:
                    if "train_loss" in run.data.metrics:
                        metrics_str += f"loss={run.data.metrics['train_loss']:.3f}"
                    if "train_accuracy" in run.data.metrics:
                        metrics_str += f", acc={run.data.metrics['train_accuracy']:.2f}"
                    if "loss" in run.data.metrics and "train_loss" not in run.data.metrics:
                        metrics_str += f"loss={run.data.metrics['loss']:.3f}"

                print(f"   • {run.info.run_name}: {run.info.status} - {metrics_str}")


if __name__ == "__main__":
    check_status()
