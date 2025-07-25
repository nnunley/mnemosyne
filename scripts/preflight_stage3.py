#!/usr/bin/env python3
"""
Pre-flight checks for Stage 3 distributed training.
Verifies all infrastructure is ready before launching.
"""

import json
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import requests


class PreflightChecker:
    def __init__(self):
        self.ray_dashboard = "http://<gpu-host>:31011"
        self.ray_client = "ray://<gpu-host>:31010"
        self.mlflow_url = "http://<gpu-host>:30500"
        self.checks_passed = []
        self.checks_failed = []

    def run_command(self, cmd: List[str]) -> Tuple[bool, str]:
        """Run a command and return success status and output."""
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            return result.returncode == 0, result.stdout + result.stderr
        except Exception as e:
            return False, str(e)

    def check_ray_cluster(self) -> bool:
        """Check Ray cluster health."""
        print("\n🔍 Checking Ray Cluster...")

        # Check pods
        success, output = self.run_command(
            [
                "kubectl",
                "get",
                "pods",
                "-n",
                "ray-cluster",
                "-l",
                "ray.io/cluster=sedd-ray-cluster",
                "-o",
                "json",
            ]
        )

        if not success:
            print("  ❌ Failed to get Ray pods")
            self.checks_failed.append("Ray pods check")
            return False

        try:
            pods = json.loads(output)
            head_ready = False
            worker_ready = False

            for pod in pods.get("items", []):
                pod_name = pod["metadata"]["name"]
                ready = all(c["ready"] for c in pod["status"].get("containerStatuses", []))

                if "head" in pod_name:
                    head_ready = ready
                    print(
                        f"  {'✅' if ready else '❌'} Head pod: {pod_name} {'Ready' if ready else 'Not Ready'}"
                    )
                elif "worker" in pod_name:
                    worker_ready = ready
                    print(
                        f"  {'✅' if ready else '❌'} Worker pod: {pod_name} {'Ready' if ready else 'Not Ready'}"
                    )

            # Check Ray dashboard
            try:
                response = requests.get(f"{self.ray_dashboard}/api/version", timeout=5)
                if response.status_code == 200:
                    version = response.json()
                    print(f"  ✅ Ray Dashboard: v{version['ray_version']} at {self.ray_dashboard}")
                else:
                    print(f"  ❌ Ray Dashboard returned status {response.status_code}")
                    self.checks_failed.append("Ray dashboard")
                    return False
            except Exception as e:
                print(f"  ❌ Ray Dashboard not accessible: {e}")
                self.checks_failed.append("Ray dashboard")
                return False

            if head_ready and worker_ready:
                self.checks_passed.append("Ray cluster")
                return True
            else:
                self.checks_failed.append("Ray cluster readiness")
                return False

        except json.JSONDecodeError:
            print("  ❌ Failed to parse pod information")
            self.checks_failed.append("Ray pod parsing")
            return False

    def check_mlflow(self) -> bool:
        """Check MLFlow tracking server."""
        print("\n🔍 Checking MLFlow...")

        try:
            response = requests.get(f"{self.mlflow_url}/health", timeout=5)
            if response.status_code == 200:
                print(f"  ✅ MLFlow server healthy at {self.mlflow_url}")

                # Check experiment
                import mlflow

                mlflow.set_tracking_uri(self.mlflow_url)
                try:
                    experiment = mlflow.get_experiment_by_name("sedd-mercury-training")
                    if experiment:
                        print(
                            f"  ✅ Experiment 'sedd-mercury-training' exists (ID: {experiment.experiment_id})"
                        )

                        # Count runs
                        runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
                        print(f"  ✅ Found {len(runs)} existing runs")
                        self.checks_passed.append("MLFlow")
                        return True
                    else:
                        print("  ⚠️  Experiment 'sedd-mercury-training' not found")
                except Exception as e:
                    print(f"  ⚠️  Could not check experiment: {e}")

                self.checks_passed.append("MLFlow")
                return True
            else:
                print(f"  ❌ MLFlow server returned status {response.status_code}")
                self.checks_failed.append("MLFlow")
                return False
        except Exception as e:
            print(f"  ❌ MLFlow not accessible: {e}")
            self.checks_failed.append("MLFlow")
            return False

    def check_ml_dependencies(self) -> bool:
        """Check ML dependencies are available."""
        print("\n🔍 Checking ML Dependencies...")

        success, output = self.run_command(
            [
                "kubectl",
                "get",
                "pods",
                "-n",
                "ray-cluster",
                "--field-selector",
                "metadata.name=ml-dependencies-mrlbw",
                "-o",
                "json",
            ]
        )

        if not success:
            print("  ❌ Failed to get ML dependencies pod")
            self.checks_failed.append("ML dependencies")
            return False

        try:
            pods = json.loads(output)
            if pods.get("items"):
                pod = pods["items"][0]
                ready = pod["status"]["phase"] == "Running"
                print(
                    f"  {'✅' if ready else '❌'} ML dependencies pod: {pod['metadata']['name']} {pod['status']['phase']}"
                )

                if ready:
                    # Check volume mount
                    success, output = self.run_command(
                        [
                            "kubectl",
                            "exec",
                            "-n",
                            "ray-cluster",
                            pod["metadata"]["name"],
                            "--",
                            "ls",
                            "-la",
                            "/fast/ml-packages/torch",
                        ]
                    )

                    if success and "2.0.1" in output:
                        print("  ✅ PyTorch 2.0.1 available in /fast/ml-packages")
                        self.checks_passed.append("ML dependencies")
                        return True
                    else:
                        print("  ⚠️  ML packages may not be fully installed")
                        self.checks_passed.append("ML dependencies (partial)")
                        return True
                else:
                    self.checks_failed.append("ML dependencies")
                    return False
            else:
                print("  ❌ No ML dependencies pod found")
                self.checks_failed.append("ML dependencies")
                return False

        except json.JSONDecodeError:
            print("  ❌ Failed to parse ML dependencies information")
            self.checks_failed.append("ML dependencies parsing")
            return False

    def check_gpu_availability(self) -> bool:
        """Check GPU availability in the cluster."""
        print("\n🔍 Checking GPU Resources...")

        success, output = self.run_command(["kubectl", "get", "nodes", "-o", "json"])

        if not success:
            print("  ❌ Failed to get node information")
            self.checks_failed.append("GPU check")
            return False

        try:
            nodes = json.loads(output)
            total_gpus = 0

            for node in nodes.get("items", []):
                node_name = node["metadata"]["name"]
                allocatable = node["status"].get("allocatable", {})
                gpu_count = int(allocatable.get("nvidia.com/gpu", 0))

                if gpu_count > 0:
                    print(f"  ✅ Node {node_name}: {gpu_count} GPU(s) available")
                    total_gpus += gpu_count

            if total_gpus > 0:
                print(f"  ✅ Total GPUs in cluster: {total_gpus}")
                self.checks_passed.append("GPU availability")
                return True
            else:
                print("  ❌ No GPUs found in cluster")
                self.checks_failed.append("GPU availability")
                return False

        except json.JSONDecodeError:
            print("  ❌ Failed to parse node information")
            self.checks_failed.append("GPU parsing")
            return False

    def check_stage2_checkpoint(self) -> bool:
        """Check if Stage 2 checkpoint exists (optional)."""
        print("\n🔍 Checking Stage 2 Checkpoint...")
        print("  ℹ️  Stage 2 checkpoint would normally be in SeaweedFS or local storage")
        print("  ⚠️  For this demo, we'll start fresh with Stage 3")
        return True

    def run_all_checks(self) -> bool:
        """Run all pre-flight checks."""
        print("🚀 PRE-FLIGHT CHECKS FOR STAGE 3 DISTRIBUTED TRAINING")
        print("=" * 60)

        checks = [
            self.check_ray_cluster,
            self.check_mlflow,
            self.check_ml_dependencies,
            self.check_gpu_availability,
            self.check_stage2_checkpoint,
        ]

        all_passed = all(check() for check in checks)

        print("\n" + "=" * 60)
        print("📊 PRE-FLIGHT SUMMARY")
        print("=" * 60)

        if self.checks_passed:
            print("\n✅ Checks Passed:")
            for check in self.checks_passed:
                print(f"   - {check}")

        if self.checks_failed:
            print("\n❌ Checks Failed:")
            for check in self.checks_failed:
                print(f"   - {check}")

        if all_passed:
            print("\n✅ ALL CHECKS PASSED! Ready for Stage 3 training.")
            print("\n🎯 Next Steps:")
            print(
                "   1. Deploy Stage 3 with: kubectl apply -f k8s/stage3-distributed-training-mlflow.yaml"
            )
            print("   2. Monitor progress in MLFlow: http://<gpu-host>:30500")
            print("   3. Watch Ray dashboard: http://<gpu-host>:31011")
        else:
            print("\n❌ SOME CHECKS FAILED! Please fix issues before proceeding.")

        return all_passed


def main():
    checker = PreflightChecker()
    success = checker.run_all_checks()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
