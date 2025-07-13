#!/usr/bin/env python3
"""
Create comprehensive monitoring dashboard for Mnemosyne training.
Sets up Grafana dashboards with panels for all key metrics.
"""

import argparse
import json
import os
from datetime import datetime

import requests

# Load environment variables
from dotenv import load_dotenv

load_dotenv(".env.cluster")

# Dashboard template for Mnemosyne training
DASHBOARD_JSON = {
    "dashboard": {
        "id": None,
        "uid": "mnemosyne-training",
        "title": "Mnemosyne Training Dashboard",
        "tags": ["mnemosyne", "training", "ray", "mlflow"],
        "timezone": "browser",
        "schemaVersion": 30,
        "version": 1,
        "refresh": "5s",
        "time": {"from": "now-1h", "to": "now"},
        "panels": [
            # Row 1: Core Metrics
            {
                "gridPos": {"h": 8, "w": 12, "x": 0, "y": 0},
                "id": 1,
                "title": "Training Loss",
                "type": "graph",
                "targets": [
                    {"expr": 'ray_train_loss{job="ray-head"}', "legendFormat": "Loss", "refId": "A"}
                ],
                "yaxes": [{"format": "short", "label": "Loss"}, {"format": "short"}],
            },
            {
                "gridPos": {"h": 8, "w": 12, "x": 12, "y": 0},
                "id": 2,
                "title": "Perplexity",
                "type": "graph",
                "targets": [
                    {
                        "expr": 'ray_train_perplexity{job="ray-head"}',
                        "legendFormat": "Perplexity",
                        "refId": "A",
                    }
                ],
                "yaxes": [{"format": "short", "label": "Perplexity"}, {"format": "short"}],
            },
            # Row 2: Ray Cluster Metrics
            {
                "gridPos": {"h": 8, "w": 8, "x": 0, "y": 8},
                "id": 3,
                "title": "Ray CPU Usage",
                "type": "graph",
                "targets": [
                    {
                        "expr": 'ray_node_cpu_utilization{job="ray-head"}',
                        "legendFormat": "{{instance}}",
                        "refId": "A",
                    }
                ],
                "yaxes": [
                    {"format": "percent", "label": "CPU %", "max": 100, "min": 0},
                    {"format": "short"},
                ],
            },
            {
                "gridPos": {"h": 8, "w": 8, "x": 8, "y": 8},
                "id": 4,
                "title": "Ray Memory Usage",
                "type": "graph",
                "targets": [
                    {
                        "expr": 'ray_node_mem_used{job="ray-head"} / ray_node_mem_total{job="ray-head"} * 100',
                        "legendFormat": "{{instance}}",
                        "refId": "A",
                    }
                ],
                "yaxes": [
                    {"format": "percent", "label": "Memory %", "max": 100, "min": 0},
                    {"format": "short"},
                ],
            },
            {
                "gridPos": {"h": 8, "w": 8, "x": 16, "y": 8},
                "id": 5,
                "title": "Active Ray Workers",
                "type": "stat",
                "targets": [{"expr": 'count(ray_node_cpu_count{job="ray-head"})', "refId": "A"}],
                "options": {
                    "graphMode": "area",
                    "colorMode": "value",
                    "orientation": "auto",
                    "reduceOptions": {"values": False, "calcs": ["lastNotNull"]},
                },
            },
            # Row 3: Model-Specific Metrics
            {
                "gridPos": {"h": 8, "w": 8, "x": 0, "y": 16},
                "id": 6,
                "title": "MoE Load Balancing Loss",
                "type": "graph",
                "targets": [
                    {
                        "expr": 'ray_train_moe_load_balancing_loss{job="ray-head"}',
                        "legendFormat": "MoE Loss",
                        "refId": "A",
                    }
                ],
                "yaxes": [{"format": "short", "label": "Loss"}, {"format": "short"}],
            },
            {
                "gridPos": {"h": 8, "w": 8, "x": 8, "y": 16},
                "id": 7,
                "title": "Memory Utilization",
                "type": "graph",
                "targets": [
                    {
                        "expr": 'ray_train_memory_utilization{job="ray-head"}',
                        "legendFormat": "Memory Util",
                        "refId": "A",
                    }
                ],
                "yaxes": [{"format": "percent", "label": "Utilization %"}, {"format": "short"}],
            },
            {
                "gridPos": {"h": 8, "w": 8, "x": 16, "y": 16},
                "id": 8,
                "title": "Reasoning Steps",
                "type": "graph",
                "targets": [
                    {
                        "expr": 'ray_train_reasoning_steps{job="ray-head"}',
                        "legendFormat": "Steps",
                        "refId": "A",
                    }
                ],
                "yaxes": [{"format": "short", "label": "Steps"}, {"format": "short"}],
            },
            # Row 4: Training Progress
            {
                "gridPos": {"h": 8, "w": 12, "x": 0, "y": 24},
                "id": 9,
                "title": "Training Steps per Second",
                "type": "graph",
                "targets": [
                    {
                        "expr": 'rate(ray_train_step{job="ray-head"}[1m])',
                        "legendFormat": "Steps/sec",
                        "refId": "A",
                    }
                ],
                "yaxes": [{"format": "short", "label": "Steps/sec"}, {"format": "short"}],
            },
            {
                "gridPos": {"h": 8, "w": 12, "x": 12, "y": 24},
                "id": 10,
                "title": "GPU Utilization",
                "type": "graph",
                "targets": [
                    {
                        "expr": 'ray_node_gpus_utilization{job="ray-head"}',
                        "legendFormat": "GPU {{gpu_id}} - {{instance}}",
                        "refId": "A",
                    }
                ],
                "yaxes": [
                    {"format": "percent", "label": "GPU %", "max": 100, "min": 0},
                    {"format": "short"},
                ],
                "nullPointMode": "null",
            },
            # Row 5: Data Pipeline Metrics
            {
                "gridPos": {"h": 8, "w": 8, "x": 0, "y": 32},
                "id": 11,
                "title": "Data Loading Throughput",
                "type": "graph",
                "targets": [
                    {
                        "expr": 'rate(ray_data_bytes_read{job="ray-head"}[1m])',
                        "legendFormat": "Bytes/sec",
                        "refId": "A",
                    }
                ],
                "yaxes": [{"format": "bytes", "label": "Throughput"}, {"format": "short"}],
            },
            {
                "gridPos": {"h": 8, "w": 8, "x": 8, "y": 32},
                "id": 12,
                "title": "Batch Queue Size",
                "type": "graph",
                "targets": [
                    {
                        "expr": 'ray_data_queue_size{job="ray-head"}',
                        "legendFormat": "Queue Size",
                        "refId": "A",
                    }
                ],
                "yaxes": [{"format": "short", "label": "Batches"}, {"format": "short"}],
            },
            {
                "gridPos": {"h": 8, "w": 8, "x": 16, "y": 32},
                "id": 13,
                "title": "S3 Request Rate",
                "type": "graph",
                "targets": [
                    {
                        "expr": "rate(seaweedfs_s3_request_total[1m])",
                        "legendFormat": "{{method}}",
                        "refId": "A",
                    }
                ],
                "yaxes": [{"format": "short", "label": "Requests/sec"}, {"format": "short"}],
            },
        ],
    },
    "overwrite": True,
}

# MLflow metrics query template
MLFLOW_PANEL = {
    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 40},
    "id": 14,
    "title": "MLflow Experiment Metrics",
    "type": "table",
    "targets": [
        {
            "expr": 'mlflow_experiment_active_runs{experiment_name="mnemosyne"}',
            "format": "table",
            "instant": True,
            "refId": "A",
        }
    ],
    "options": {"showHeader": True},
}


def create_dashboard(grafana_url: str, api_key: str = None):
    """Create or update the Mnemosyne training dashboard."""

    headers = {"Content-Type": "application/json", "Accept": "application/json"}

    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # Add MLflow panel if available
    DASHBOARD_JSON["dashboard"]["panels"].append(MLFLOW_PANEL)

    # Create dashboard
    url = f"{grafana_url}/api/dashboards/db"
    response = requests.post(url, json=DASHBOARD_JSON, headers=headers)

    if response.status_code == 200:
        result = response.json()
        print(f"✅ Dashboard created successfully!")
        print(f"📊 Dashboard URL: {grafana_url}/d/{result['uid']}/mnemosyne-training-dashboard")
        return result
    else:
        print(f"❌ Failed to create dashboard: {response.status_code}")
        print(f"Response: {response.text}")
        return None


def setup_prometheus_recording_rules():
    """Create Prometheus recording rules for efficient queries."""

    recording_rules = {
        "groups": [
            {
                "name": "mnemosyne_training",
                "interval": "15s",
                "rules": [
                    {
                        "record": "mnemosyne:training:loss_5m",
                        "expr": "avg_over_time(ray_train_loss[5m])",
                    },
                    {
                        "record": "mnemosyne:training:perplexity_5m",
                        "expr": "avg_over_time(ray_train_perplexity[5m])",
                    },
                    {
                        "record": "mnemosyne:training:steps_per_second",
                        "expr": "rate(ray_train_step[1m])",
                    },
                    {
                        "record": "mnemosyne:cluster:total_cpu_usage",
                        "expr": "avg(ray_node_cpu_utilization)",
                    },
                    {
                        "record": "mnemosyne:cluster:total_memory_usage",
                        "expr": "avg(ray_node_mem_used / ray_node_mem_total)",
                    },
                ],
            }
        ]
    }

    # Save to file for Prometheus configuration
    with open("prometheus-mnemosyne-rules.yml", "w") as f:
        import yaml

        yaml.dump(recording_rules, f)

    print("📝 Prometheus recording rules saved to: prometheus-mnemosyne-rules.yml")
    print("   Add this file to your Prometheus configuration")


def create_alert_rules():
    """Create alerting rules for training issues."""

    alert_rules = {
        "groups": [
            {
                "name": "mnemosyne_alerts",
                "rules": [
                    {
                        "alert": "HighTrainingLoss",
                        "expr": "mnemosyne:training:loss_5m > 10",
                        "for": "5m",
                        "annotations": {
                            "summary": "Training loss is abnormally high",
                            "description": "Loss has been above 10 for 5 minutes",
                        },
                    },
                    {
                        "alert": "TrainingStalled",
                        "expr": "mnemosyne:training:steps_per_second < 0.1",
                        "for": "5m",
                        "annotations": {
                            "summary": "Training has stalled",
                            "description": "Less than 0.1 steps/second for 5 minutes",
                        },
                    },
                    {
                        "alert": "HighMemoryUsage",
                        "expr": "mnemosyne:cluster:total_memory_usage > 0.9",
                        "for": "2m",
                        "annotations": {
                            "summary": "High memory usage in Ray cluster",
                            "description": "Memory usage above 90% for 2 minutes",
                        },
                    },
                    {
                        "alert": "WorkerNodeDown",
                        "expr": "count(ray_node_cpu_count) < 2",
                        "for": "1m",
                        "annotations": {
                            "summary": "Ray worker node is down",
                            "description": "Less than 2 Ray nodes active",
                        },
                    },
                ],
            }
        ]
    }

    with open("prometheus-mnemosyne-alerts.yml", "w") as f:
        import yaml

        yaml.dump(alert_rules, f)

    print("🚨 Alert rules saved to: prometheus-mnemosyne-alerts.yml")


def main():
    parser = argparse.ArgumentParser(description="Setup Mnemosyne training dashboard")
    parser.add_argument(
        "--grafana-url",
        default=os.getenv("GRAFANA_URL", "http://<gpu-host>:30301"),
        help="Grafana URL",
    )
    parser.add_argument(
        "--api-key", default=os.getenv("GRAFANA_API_KEY"), help="Grafana API key (optional)"
    )
    parser.add_argument(
        "--setup-rules",
        action="store_true",
        help="Also create Prometheus recording and alert rules",
    )

    args = parser.parse_args()

    print("📊 Setting up Mnemosyne Training Dashboard")
    print("=" * 50)

    # Create Grafana dashboard
    create_dashboard(args.grafana_url, args.api_key)

    # Setup Prometheus rules if requested
    if args.setup_rules:
        print("\n📝 Creating Prometheus rules...")
        setup_prometheus_recording_rules()
        create_alert_rules()

    print("\n✅ Dashboard setup complete!")
    print("\n📋 Next steps:")
    print("1. Open Grafana: " + args.grafana_url)
    print("2. Navigate to Dashboards → Mnemosyne Training Dashboard")
    print("3. Start training with: python scripts/train-mnemosyne-ray-data.py")
    print("4. Watch metrics update in real-time!")

    if args.setup_rules:
        print("\n5. Add Prometheus rules to your prometheus.yml:")
        print("   rule_files:")
        print("     - prometheus-mnemosyne-rules.yml")
        print("     - prometheus-mnemosyne-alerts.yml")


if __name__ == "__main__":
    main()
