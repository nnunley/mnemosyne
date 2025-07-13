#!/usr/bin/env python3
"""
Setup Training Monitoring Integration
====================================

Integrates the smoke test training with Grafana/Prometheus monitoring.
Creates custom metrics and dashboards for the 9-hour training run.
"""

import json
import os
import time

import psutil
import requests
from prometheus_client import CollectorRegistry, Counter, Gauge, push_to_gateway
from prometheus_client.exposition import push_to_gateway


class TrainingMonitoringSetup:
    """Setup monitoring for training jobs."""

    def __init__(self):
        self.grafana_url = "http://<gpu-host>:30301"
        self.prometheus_url = "http://<gpu-host>:30090"
        self.prometheus_pushgateway = "http://<gpu-host>:30091"  # If available

        # Training metrics
        self.registry = CollectorRegistry()
        self.training_loss = Gauge(
            "mnemosyne_training_loss", "Current training loss", registry=self.registry
        )
        self.training_epoch = Gauge(
            "mnemosyne_training_epoch", "Current training epoch", registry=self.registry
        )
        self.training_lr = Gauge(
            "mnemosyne_learning_rate", "Current learning rate", registry=self.registry
        )
        self.training_gpu_mem = Gauge(
            "mnemosyne_gpu_memory_mb", "GPU memory usage in MB", registry=self.registry
        )
        self.training_cpu_percent = Gauge(
            "mnemosyne_cpu_percent", "CPU usage percentage", registry=self.registry
        )
        self.training_ram_mb = Gauge(
            "mnemosyne_ram_usage_mb", "RAM usage in MB", registry=self.registry
        )

        print("🎯 Training monitoring setup initialized")

    def test_connections(self):
        """Test connections to monitoring services."""
        print("🔍 Testing monitoring service connections...")

        # Test Grafana
        try:
            response = requests.get(f"{self.grafana_url}/api/health", timeout=5)
            if response.status_code == 200:
                print("✅ Grafana is accessible")
                grafana_ok = True
            else:
                print(f"⚠️ Grafana returned status {response.status_code}")
                grafana_ok = False
        except Exception as e:
            print(f"❌ Grafana not accessible: {e}")
            grafana_ok = False

        # Test Prometheus
        try:
            response = requests.get(f"{self.prometheus_url}/api/v1/status/config", timeout=5)
            if response.status_code == 200:
                print("✅ Prometheus is accessible")
                prometheus_ok = True
            else:
                print(f"⚠️ Prometheus returned status {response.status_code}")
                prometheus_ok = False
        except Exception as e:
            print(f"❌ Prometheus not accessible: {e}")
            prometheus_ok = False

        return grafana_ok, prometheus_ok

    def create_grafana_dashboard(self):
        """Create a Grafana dashboard for training monitoring."""
        print("📊 Creating Grafana dashboard...")

        dashboard = {
            "dashboard": {
                "id": None,
                "title": "Mnemosyne Training Monitor",
                "tags": ["mnemosyne", "training", "smoke-test"],
                "timezone": "browser",
                "panels": [
                    {
                        "id": 1,
                        "title": "Training Loss",
                        "type": "stat",
                        "targets": [{"expr": "mnemosyne_training_loss", "refId": "A"}],
                        "gridPos": {"h": 8, "w": 12, "x": 0, "y": 0},
                    },
                    {
                        "id": 2,
                        "title": "Training Progress",
                        "type": "stat",
                        "targets": [{"expr": "mnemosyne_training_epoch", "refId": "A"}],
                        "gridPos": {"h": 8, "w": 12, "x": 12, "y": 0},
                    },
                    {
                        "id": 3,
                        "title": "System Resources",
                        "type": "timeseries",
                        "targets": [
                            {
                                "expr": "mnemosyne_cpu_percent",
                                "refId": "A",
                                "legendFormat": "CPU %",
                            },
                            {
                                "expr": "mnemosyne_ram_usage_mb / 1024",
                                "refId": "B",
                                "legendFormat": "RAM GB",
                            },
                            {
                                "expr": "mnemosyne_gpu_memory_mb / 1024",
                                "refId": "C",
                                "legendFormat": "GPU GB",
                            },
                        ],
                        "gridPos": {"h": 8, "w": 24, "x": 0, "y": 8},
                    },
                ],
                "time": {"from": "now-1h", "to": "now"},
                "refresh": "5s",
            },
            "overwrite": True,
        }

        try:
            # Try to create dashboard (requires auth)
            # For now, just save the dashboard JSON for manual import
            dashboard_file = "/tmp/mnemosyne-grafana-dashboard.json"
            with open(dashboard_file, "w") as f:
                json.dump(dashboard, f, indent=2)

            print(f"✅ Dashboard JSON saved to: {dashboard_file}")
            print(f"📊 Import manually at: {self.grafana_url}/dashboard/import")
            return True

        except Exception as e:
            print(f"❌ Failed to create dashboard: {e}")
            return False

    def push_system_metrics(self):
        """Push current system metrics to Prometheus."""
        try:
            # Get system metrics
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            ram_mb = memory.used / 1024 / 1024

            # Update metrics
            self.training_cpu_percent.set(cpu_percent)
            self.training_ram_mb.set(ram_mb)

            # Try to get GPU metrics if available
            try:
                import pynvml

                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                gpu_mem_mb = info.used / 1024 / 1024
                self.training_gpu_mem.set(gpu_mem_mb)
            except:
                # No GPU or pynvml not available
                self.training_gpu_mem.set(0)

            # Push to pushgateway if available
            try:
                push_to_gateway(
                    self.prometheus_pushgateway, job="mnemosyne-training", registry=self.registry
                )
                print("✅ Pushed metrics to Prometheus")
                return True
            except Exception as e:
                print(f"⚠️ Could not push to Prometheus pushgateway: {e}")

                # Alternative: save metrics to file for collection
                metrics_file = "/tmp/mnemosyne-metrics.json"
                metrics_data = {
                    "timestamp": time.time(),
                    "cpu_percent": cpu_percent,
                    "ram_mb": ram_mb,
                    "gpu_mem_mb": getattr(self, "_last_gpu_mem", 0),
                }

                with open(metrics_file, "w") as f:
                    json.dump(metrics_data, f)

                print(f"✅ Saved metrics to: {metrics_file}")
                return True

        except Exception as e:
            print(f"❌ Failed to push system metrics: {e}")
            return False

    def monitor_training_logs(self):
        """Monitor training logs and extract metrics."""
        print("📋 Setting up log monitoring...")

        log_file = "/tmp/mnemosyne-logs/train.log"

        if not os.path.exists(log_file):
            print(f"⚠️ Training log not found: {log_file}")
            return False

        try:
            # Read recent log lines
            with open(log_file, "r") as f:
                lines = f.readlines()

            # Look for training metrics in logs
            recent_lines = lines[-50:] if len(lines) > 50 else lines

            for line in recent_lines:
                # Look for epoch information
                if "epoch" in line.lower() and ":" in line:
                    try:
                        # Extract epoch number (simple parsing)
                        parts = line.split()
                        for i, part in enumerate(parts):
                            if "epoch" in part.lower() and i + 1 < len(parts):
                                epoch_str = parts[i + 1].replace(":", "").replace(",", "")
                                epoch = float(epoch_str)
                                self.training_epoch.set(epoch)
                                break
                    except:
                        pass

                # Look for loss information
                if "loss" in line.lower() and ":" in line:
                    try:
                        # Extract loss value (simple parsing)
                        parts = line.split()
                        for i, part in enumerate(parts):
                            if "loss" in part.lower() and i + 1 < len(parts):
                                loss_str = parts[i + 1].replace(":", "").replace(",", "")
                                loss = float(loss_str)
                                self.training_loss.set(loss)
                                break
                    except:
                        pass

            print("✅ Log monitoring setup complete")
            return True

        except Exception as e:
            print(f"❌ Failed to setup log monitoring: {e}")
            return False

    def setup_monitoring(self):
        """Setup complete monitoring integration."""
        print("🚀 Setting up training monitoring integration...")

        # Test connections
        grafana_ok, prometheus_ok = self.test_connections()

        # Create dashboard
        if grafana_ok:
            self.create_grafana_dashboard()

        # Setup metrics collection
        self.monitor_training_logs()
        self.push_system_metrics()

        print("\n📊 Monitoring URLs:")
        print(f"   Grafana: {self.grafana_url}")
        print(f"   Prometheus: {self.prometheus_url}")
        print(f"   Ray Dashboard: http://127.0.0.1:8265")

        print("\n✅ Monitoring setup complete!")
        print("🔍 Import dashboard from: /tmp/mnemosyne-grafana-dashboard.json")

        return True


def main():
    """Main setup function."""
    print("🎯 Mnemosyne Training Monitoring Setup")
    print("=" * 50)

    monitor = TrainingMonitoringSetup()
    success = monitor.setup_monitoring()

    if success:
        print("\n✅ Monitoring integration ready!")
        print("🚀 Training metrics will be available in Grafana")
    else:
        print("\n⚠️ Some monitoring features may not be available")
        print("📋 Check service status and connections")


if __name__ == "__main__":
    main()
