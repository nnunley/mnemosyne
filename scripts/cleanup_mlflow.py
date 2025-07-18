#!/usr/bin/env python3
"""
Clean up old MLflow experiments
"""
import os
import subprocess
import sys


def main():
    # Install mlflow if not present
    try:
        import mlflow
    except ImportError:
        print("Installing mlflow...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "mlflow"])
        import mlflow

    from mlflow.tracking import MlflowClient

    # Connect to MLflow - use the external NodePort
    mlflow_uri = "http://<gpu-host>:30500"
    print(f"Connecting to MLflow at {mlflow_uri}")
    mlflow.set_tracking_uri(mlflow_uri)
    client = MlflowClient()

    print("\n🧹 MLflow Experiment Cleanup")
    print("=" * 50)

    # List all experiments
    experiments = client.search_experiments()
    print(f"\nFound {len(experiments)} experiments:")

    deleted_count = 0
    for exp in experiments:
        print(f"\nExperiment ID: {exp.experiment_id}")
        print(f"  Name: {exp.name}")
        print(f"  Lifecycle: {exp.lifecycle_stage}")

        # Skip Default experiment (ID 0)
        if exp.experiment_id == "0":
            print("  ⚠️  Skipping Default experiment")
            continue

        # Get runs for this experiment
        try:
            runs = client.search_runs(experiment_ids=[exp.experiment_id])
            print(f"  Runs: {len(runs)}")
        except Exception as e:
            print(f"  Could not get runs: {e}")
            runs = []

        # Ask for confirmation
        response = input(f"  Delete experiment '{exp.name}'? (y/N): ").lower()
        if response == "y":
            try:
                client.delete_experiment(exp.experiment_id)
                print(f"  ✅ Deleted experiment: {exp.name}")
                deleted_count += 1
            except Exception as e:
                print(f"  ❌ Failed to delete experiment: {e}")
        else:
            print("  ⏭️  Skipped")

    print("\n" + "=" * 50)
    print("🎯 Cleanup Summary:")
    print(f"  Deleted {deleted_count} experiments")

    # List remaining experiments
    remaining = client.search_experiments(view_type=mlflow.entities.ViewType.ACTIVE_ONLY)
    print(f"  Active experiments remaining: {len(remaining)}")

    for exp in remaining:
        try:
            runs = client.search_runs(experiment_ids=[exp.experiment_id])
            run_count = len(runs)
        except:
            run_count = "?"
        print(f"    - {exp.name} (ID: {exp.experiment_id}, Runs: {run_count})")

    print("\n✅ Cleanup completed!")


if __name__ == "__main__":
    main()
