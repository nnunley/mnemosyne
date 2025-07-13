#!/usr/bin/env python3
"""
Monitor ongoing training runs in MLflow
"""

import json
import time
from datetime import datetime

import requests
from dotenv import load_dotenv

# Load environment
load_dotenv(".env.cluster")

MLFLOW_URI = "http://<gpu-host>:30500"


def get_experiments():
    """Get all experiments"""
    response = requests.get(f"{MLFLOW_URI}/api/2.0/mlflow/experiments/search")
    data = response.json()
    return data.get("experiments", [])


def get_runs(experiment_id, max_results=10):
    """Get runs for an experiment"""
    response = requests.post(
        f"{MLFLOW_URI}/api/2.0/mlflow/runs/search",
        json={"experiment_ids": [experiment_id], "max_results": max_results},
    )
    return response.json().get("runs", [])


def format_time(timestamp_ms):
    """Format timestamp"""
    if timestamp_ms:
        return datetime.fromtimestamp(timestamp_ms / 1000).strftime("%Y-%m-%d %H:%M:%S")
    return "N/A"


def format_duration(start_ms, end_ms=None):
    """Format duration"""
    if not start_ms:
        return "N/A"
    end = end_ms if end_ms else time.time() * 1000
    duration_s = (end - start_ms) / 1000
    hours = int(duration_s // 3600)
    minutes = int((duration_s % 3600) // 60)
    seconds = int(duration_s % 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def monitor():
    """Monitor training progress"""
    print("📊 MLflow Training Monitor")
    print("=" * 80)
    print(f"🔗 MLflow UI: {MLFLOW_URI}")
    print("=" * 80)

    # Get experiments
    experiments = get_experiments()

    for exp in experiments:
        if exp["lifecycle_stage"] != "active":
            continue

        print(f"\n📁 Experiment: {exp['name']} (ID: {exp['experiment_id']})")

        # Get runs
        runs = get_runs(exp["experiment_id"])

        if not runs:
            print("   No runs found")
            continue

        for run in runs[:5]:  # Show top 5 runs
            info = run["info"]
            data = run["data"]

            print(f"\n   🏃 Run: {info['run_name']} ({info['run_id'][:8]}...)")
            print(f"      Status: {info['status']}")
            print(f"      Started: {format_time(info['start_time'])}")

            if info["status"] == "FINISHED":
                print(f"      Ended: {format_time(info['end_time'])}")
                print(f"      Duration: {format_duration(info['start_time'], info['end_time'])}")
            else:
                print(f"      Duration: {format_duration(info['start_time'])}")

            # Show metrics
            if data.get("metrics"):
                print("      Metrics:")
                important_metrics = [
                    "train_loss",
                    "train_accuracy",
                    "train_perplexity",
                    "best_loss",
                    "loss",
                    "accuracy",
                    "perplexity",
                    "epoch_loss",
                    "epoch_accuracy",
                    "tokens_per_second",
                ]

                for metric_name in important_metrics:
                    if metric_name in data["metrics"]:
                        value = data["metrics"][metric_name]
                        if "loss" in metric_name:
                            print(f"         {metric_name}: {value:.4f}")
                        elif "accuracy" in metric_name:
                            print(f"         {metric_name}: {value:.3f}")
                        elif "perplexity" in metric_name:
                            print(f"         {metric_name}: {value:.2f}")
                        else:
                            print(f"         {metric_name}: {value:.1f}")

            # Show key parameters
            if data.get("params"):
                params = data["params"]
                key_params = ["d_model", "n_layers", "learning_rate", "batch_size"]
                shown_params = []
                for param in key_params:
                    if param in params:
                        shown_params.append(f"{param}={params[param]}")
                if shown_params:
                    print(f"      Config: {', '.join(shown_params)}")


if __name__ == "__main__":
    monitor()
