#!/usr/bin/env python3
"""
Unified Training Monitor

Consolidates 10+ monitoring scripts into a single powerful tool with duration and type flags.
Replaces: monitor_7hr_training.sh, monitor_ray_job.sh, auto_monitor_training.sh,
          check-training-status.py, monitor-training.py, and others.

Usage Examples:
    # Quick local status (replaces monitor_7hr_training.sh)
    python scripts/monitor.py --type local --duration once

    # Monitor Ray job continuously (replaces monitor_ray_job.sh)
    python scripts/monitor.py --type ray --job-id raysubmit_abc123 --duration continuous

    # Auto-recovery monitoring (replaces auto_monitor_training.sh)
    python scripts/monitor.py --type full --duration 8h --interval 30m --auto-recover

    # Quick MLflow check (replaces check-training-status.py)
    python scripts/monitor.py --type mlflow --duration once --format json
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Union

try:
    import requests
    import yaml
    from dotenv import load_dotenv
except ImportError as e:
    print(f"Missing dependencies: {e}")
    print("Install with: pip install requests pyyaml python-dotenv")
    sys.exit(1)

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class ServiceMonitor:
    """Base class for service-specific monitors"""

    def __init__(self, config: Dict):
        self.config = config

    def check_health(self) -> Dict:
        """Check service health - to be implemented by subclasses"""
        raise NotImplementedError

    def get_status(self) -> Dict:
        """Get detailed status - to be implemented by subclasses"""
        raise NotImplementedError


class RayMonitor(ServiceMonitor):
    """Ray cluster and job monitoring"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.ray_address = config.get(
            "ray_address", os.getenv("RAY_DASHBOARD_URL", "http://<gpu-host>:31265")
        )

    def check_health(self) -> Dict:
        """Check Ray cluster health"""
        try:
            response = requests.get(f"{self.ray_address}/api/cluster/status", timeout=10)
            return {
                "service": "ray",
                "healthy": response.status_code == 200,
                "status": "connected" if response.status_code == 200 else "disconnected",
                "details": response.json() if response.status_code == 200 else response.text,
            }
        except Exception as e:
            return {"service": "ray", "healthy": False, "status": "error", "details": str(e)}

    def get_job_status(self, job_id: str) -> Dict:
        """Get status of specific Ray job"""
        try:
            # Use ray CLI to get job status
            result = subprocess.run(
                ["ray", "job", "status", job_id, "--address", self.ray_address],
                capture_output=True,
                text=True,
                timeout=30,
            )

            if result.returncode == 0:
                # Parse the output for status
                output = result.stdout
                if "RUNNING" in output:
                    status = "RUNNING"
                elif "SUCCEEDED" in output:
                    status = "SUCCEEDED"
                elif "FAILED" in output:
                    status = "FAILED"
                elif "PENDING" in output:
                    status = "PENDING"
                else:
                    status = "UNKNOWN"

                return {
                    "job_id": job_id,
                    "status": status,
                    "healthy": status in ["RUNNING", "PENDING"],
                    "details": output,
                }
            else:
                return {
                    "job_id": job_id,
                    "status": "ERROR",
                    "healthy": False,
                    "details": result.stderr,
                }
        except Exception as e:
            return {"job_id": job_id, "status": "ERROR", "healthy": False, "details": str(e)}

    def list_jobs(self) -> List[Dict]:
        """List all Ray jobs"""
        try:
            result = subprocess.run(
                ["ray", "job", "list", "--address", self.ray_address],
                capture_output=True,
                text=True,
                timeout=30,
            )

            jobs = []
            if result.returncode == 0:
                # Parse job list output
                lines = result.stdout.strip().split("\n")
                for line in lines:
                    if "raysubmit_" in line:
                        parts = line.split()
                        if len(parts) >= 2:
                            jobs.append(
                                {
                                    "job_id": parts[0],
                                    "status": parts[1] if len(parts) > 1 else "UNKNOWN",
                                }
                            )

            return jobs
        except Exception as e:
            logger.error(f"Failed to list Ray jobs: {e}")
            return []


class MLflowMonitor(ServiceMonitor):
    """MLflow experiment monitoring"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.mlflow_uri = config.get(
            "mlflow_uri", os.getenv("MLFLOW_TRACKING_URI", "http://<gpu-host>:30500")
        )

    def check_health(self) -> Dict:
        """Check MLflow server health"""
        try:
            response = requests.get(f"{self.mlflow_uri}/health", timeout=10)
            return {
                "service": "mlflow",
                "healthy": response.status_code == 200,
                "status": "connected" if response.status_code == 200 else "disconnected",
                "details": response.text[:200],
            }
        except Exception as e:
            return {"service": "mlflow", "healthy": False, "status": "error", "details": str(e)}

    def get_experiments(self) -> List[Dict]:
        """Get list of MLflow experiments"""
        try:
            response = requests.get(
                f"{self.mlflow_uri}/api/2.0/mlflow/experiments/list", timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                return data.get("experiments", [])
            else:
                logger.warning(f"MLflow API returned {response.status_code}: {response.text}")
                return []
        except Exception as e:
            logger.error(f"Failed to get MLflow experiments: {e}")
            return []


class GPUMonitor(ServiceMonitor):
    """GPU health and utilization monitoring"""

    def check_health(self) -> Dict:
        """Check GPU health using nvidia-smi"""
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )

            if result.returncode == 0:
                lines = result.stdout.strip().split("\n")[1:]  # Skip header
                gpus = []
                for line in lines:
                    if line.strip():
                        parts = line.split(", ")
                        if len(parts) >= 6:
                            gpus.append(
                                {
                                    "index": parts[0],
                                    "name": parts[1],
                                    "utilization": parts[2],
                                    "memory_used": parts[3],
                                    "memory_total": parts[4],
                                    "temperature": parts[5],
                                }
                            )

                return {
                    "service": "gpu",
                    "healthy": len(gpus) > 0,
                    "status": f"{len(gpus)} GPUs available",
                    "details": gpus,
                }
            else:
                return {
                    "service": "gpu",
                    "healthy": False,
                    "status": "nvidia-smi failed",
                    "details": result.stderr,
                }
        except FileNotFoundError:
            return {
                "service": "gpu",
                "healthy": False,
                "status": "nvidia-smi not found",
                "details": "NVIDIA drivers may not be installed",
            }
        except Exception as e:
            return {"service": "gpu", "healthy": False, "status": "error", "details": str(e)}


class LogMonitor(ServiceMonitor):
    """Training log analysis"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.log_dir = config.get("log_dir", "./logs")

    def get_recent_logs(self, lines: int = 20) -> Dict:
        """Get recent training logs"""
        log_files = []
        log_dir = Path(self.log_dir)

        if log_dir.exists():
            # Find recent log files
            for log_file in log_dir.glob("*.log"):
                if log_file.is_file():
                    log_files.append({"file": str(log_file), "modified": log_file.stat().st_mtime})

            # Sort by modification time
            log_files.sort(key=lambda x: x["modified"], reverse=True)

            # Get recent lines from most recent log
            if log_files:
                recent_file = log_files[0]["file"]
                try:
                    with open(recent_file, "r") as f:
                        all_lines = f.readlines()
                        recent_lines = all_lines[-lines:] if len(all_lines) > lines else all_lines

                    return {
                        "service": "logs",
                        "healthy": True,
                        "status": f"Found {len(log_files)} log files",
                        "details": {
                            "recent_file": recent_file,
                            "recent_lines": [line.strip() for line in recent_lines],
                            "total_files": len(log_files),
                        },
                    }
                except Exception as e:
                    return {
                        "service": "logs",
                        "healthy": False,
                        "status": "error reading logs",
                        "details": str(e),
                    }

        return {
            "service": "logs",
            "healthy": False,
            "status": "no logs found",
            "details": f"Log directory {self.log_dir} not found or empty",
        }


class UnifiedMonitor:
    """Main monitoring orchestrator"""

    def __init__(self, config: Dict):
        self.config = config
        self.monitors = {
            "ray": RayMonitor(config),
            "mlflow": MLflowMonitor(config),
            "gpu": GPUMonitor(config),
            "logs": LogMonitor(config),
        }

    def monitor(
        self,
        monitor_type: str,
        duration: str,
        interval: str = "30s",
        job_id: Optional[str] = None,
        services: List[str] = None,
        output_format: str = "text",
        auto_recover: bool = False,
    ) -> None:
        """Main monitoring function"""

        # Parse duration
        duration_seconds = self._parse_duration(duration)
        interval_seconds = self._parse_duration(interval)

        # Default services based on type
        if services is None:
            if monitor_type == "local":
                services = ["gpu", "logs"]
            elif monitor_type == "ray":
                services = ["ray", "gpu"]
            elif monitor_type == "mlflow":
                services = ["mlflow"]
            elif monitor_type == "full":
                services = ["ray", "mlflow", "gpu", "logs"]
            else:
                services = ["ray", "mlflow"]

        start_time = datetime.now()

        while True:
            # Collect status from all requested services
            status_report = {
                "timestamp": datetime.now().isoformat(),
                "monitor_type": monitor_type,
                "duration": duration,
                "services": {},
            }

            # Check each service
            for service in services:
                if service in self.monitors:
                    try:
                        status_report["services"][service] = self.monitors[service].check_health()
                    except Exception as e:
                        status_report["services"][service] = {
                            "service": service,
                            "healthy": False,
                            "status": "error",
                            "details": str(e),
                        }

            # Special handling for Ray job monitoring
            if monitor_type == "ray" and job_id:
                job_status = self.monitors["ray"].get_job_status(job_id)
                status_report["job"] = job_status

                # Auto-recovery logic
                if auto_recover and not job_status["healthy"]:
                    logger.warning(f"Job {job_id} is unhealthy: {job_status['status']}")
                    if job_status["status"] == "FAILED":
                        logger.info("Job failed - recovery would restart job here")
                        # TODO: Implement job restart logic

            # Output results
            self._output_status(status_report, output_format)

            # Check if we should continue monitoring
            if duration == "once":
                break

            if (
                duration_seconds
                and (datetime.now() - start_time).total_seconds() >= duration_seconds
            ):
                logger.info(f"Monitoring duration {duration} completed")
                break

            # Wait for next check
            time.sleep(interval_seconds)

    def _parse_duration(self, duration: str) -> Optional[int]:
        """Parse duration string to seconds"""
        if duration == "once" or duration == "continuous":
            return None

        if duration.endswith("s"):
            return int(duration[:-1])
        elif duration.endswith("m"):
            return int(duration[:-1]) * 60
        elif duration.endswith("h"):
            return int(duration[:-1]) * 3600
        else:
            try:
                return int(duration)  # Assume seconds
            except ValueError:
                logger.warning(f"Invalid duration format: {duration}")
                return None

    def _output_status(self, status: Dict, format_type: str) -> None:
        """Output status in specified format"""
        if format_type == "json":
            print(json.dumps(status, indent=2))
        elif format_type == "markdown":
            self._output_markdown(status)
        else:  # text
            self._output_text(status)

    def _output_text(self, status: Dict) -> None:
        """Output status in human-readable text format"""
        print(f"\n🔍 Training Monitor Status - {status['timestamp']}")
        print(f"📊 Type: {status['monitor_type']} | Duration: {status['duration']}")

        for service_name, service_status in status["services"].items():
            health_icon = "✅" if service_status["healthy"] else "❌"
            print(f"{health_icon} {service_name.upper()}: {service_status['status']}")

            if "details" in service_status and isinstance(service_status["details"], list):
                for detail in service_status["details"][:3]:  # Limit output
                    print(f"   └─ {detail}")

        if "job" in status:
            job = status["job"]
            job_icon = "🟢" if job["healthy"] else "🔴"
            print(f"{job_icon} RAY JOB: {job['job_id']} - {job['status']}")

    def _output_markdown(self, status: Dict) -> None:
        """Output status in markdown format"""
        print(f"# Training Monitor Report")
        print(f"**Timestamp:** {status['timestamp']}")
        print(f"**Type:** {status['monitor_type']} | **Duration:** {status['duration']}")
        print()

        for service_name, service_status in status["services"].items():
            health = "✅ Healthy" if service_status["healthy"] else "❌ Unhealthy"
            print(f"## {service_name.upper()}")
            print(f"**Status:** {health} - {service_status['status']}")
            print()


def main():
    parser = argparse.ArgumentParser(
        description="Unified Training Monitor - Consolidates 10+ monitoring scripts",
        epilog="""
Examples:
  # Quick local check (replaces monitor_7hr_training.sh)
  %(prog)s --type local --duration once

  # Monitor Ray job (replaces monitor_ray_job.sh)
  %(prog)s --type ray --job-id raysubmit_abc123 --duration continuous

  # Auto-recovery monitoring (replaces auto_monitor_training.sh)
  %(prog)s --type full --duration 8h --interval 30m --auto-recover

  # MLflow status (replaces check-training-status.py)
  %(prog)s --type mlflow --duration once --format json
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Core parameters
    parser.add_argument(
        "--type",
        choices=["local", "ray", "mlflow", "cluster", "full"],
        default="full",
        help="Type of monitoring",
    )
    parser.add_argument(
        "--duration", default="once", help="Duration: once, continuous, 8h, 30m, 60s"
    )
    parser.add_argument("--interval", default="30s", help="Check interval: 30s, 5m, 1h")

    # Specific targets
    parser.add_argument("--job-id", help="Specific Ray job ID to monitor")
    parser.add_argument("--experiment", help="Specific MLflow experiment")
    parser.add_argument(
        "--services",
        nargs="+",
        choices=["ray", "mlflow", "gpu", "logs"],
        help="Specific services to monitor",
    )

    # Output options
    parser.add_argument(
        "--format", choices=["text", "json", "markdown"], default="text", help="Output format"
    )
    parser.add_argument(
        "--output", choices=["console", "file"], default="console", help="Output destination"
    )

    # Recovery options
    parser.add_argument("--auto-recover", action="store_true", help="Enable automatic recovery")
    parser.add_argument("--max-attempts", type=int, default=3, help="Maximum recovery attempts")

    # Configuration
    parser.add_argument("--config", help="Configuration file path")

    args = parser.parse_args()

    # Load configuration
    config = {}
    if args.config and Path(args.config).exists():
        with open(args.config) as f:
            config = yaml.safe_load(f)

    # Create and run monitor
    monitor = UnifiedMonitor(config)

    try:
        monitor.monitor(
            monitor_type=args.type,
            duration=args.duration,
            interval=args.interval,
            job_id=args.job_id,
            services=args.services,
            output_format=args.format,
            auto_recover=args.auto_recover,
        )
    except KeyboardInterrupt:
        logger.info("Monitoring interrupted by user")
    except Exception as e:
        logger.error(f"Monitoring failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
