#!/usr/bin/env python3
"""
Mnemosyne Distributed Hyperparameter Optimization
Uses Ray Tune with our custom hyperparameter system on the Kubernetes cluster
"""

import os
import sys
from pathlib import Path

import torch
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Load environment
load_dotenv(".env.cluster")

from src.training.ray_tune_integration import (
    run_architecture_optimization,
    run_efficiency_optimization,
    run_hyperparameter_optimization,
    run_learning_rate_optimization,
    run_quick_hpo_test,
)

# Ray cluster configuration
RAY_ADDRESS = "ray://<gpu-host>:30005"
MLFLOW_URI = "http://<gpu-host>:30500"


def main():
    """Run Mnemosyne hyperparameter optimization on Ray cluster."""
    print("🚀 Mnemosyne Distributed Hyperparameter Optimization")
    print("=" * 60)
    print(f"Ray Cluster: {RAY_ADDRESS}")
    print(f"MLflow UI: {MLFLOW_URI}")
    print()

    # Set MLflow URI
    os.environ["MLFLOW_TRACKING_URI"] = MLFLOW_URI

    import argparse

    parser = argparse.ArgumentParser(description="Mnemosyne Ray Tune HPO")
    parser.add_argument(
        "--experiment",
        default="efficiency",
        choices=["quick_test", "full_hpo", "lr_opt", "arch_opt", "eff_opt"],
        help="Type of optimization experiment",
    )
    parser.add_argument(
        "--num-samples", type=int, default=20, help="Number of hyperparameter trials"
    )
    parser.add_argument("--max-epochs", type=int, default=10, help="Maximum epochs per trial")
    parser.add_argument(
        "--gpus-per-trial", type=float, default=0.5, help="GPUs per trial (0.5 = 2 trials per GPU)"
    )
    parser.add_argument(
        "--search-algorithm",
        default="optuna",
        choices=["optuna", "hyperopt", "random"],
        help="Search algorithm",
    )
    parser.add_argument(
        "--scheduler", default="asha", choices=["asha", "pbt", "fifo"], help="Trial scheduler"
    )
    parser.add_argument(
        "--base-config",
        default="efficiency",
        choices=["baseline", "memory", "efficiency", "full"],
        help="Base configuration to optimize from",
    )

    args = parser.parse_args()

    try:
        if args.experiment == "quick_test":
            print("🧪 Running quick HPO test...")
            results = run_quick_hpo_test()

        elif args.experiment == "full_hpo":
            print("🔬 Running comprehensive hyperparameter optimization...")
            results = run_hyperparameter_optimization(
                experiment_name="mnemosyne_comprehensive_hpo",
                num_samples=args.num_samples,
                max_epochs=args.max_epochs,
                gpus_per_trial=args.gpus_per_trial,
                search_algorithm=args.search_algorithm,
                scheduler=args.scheduler,
                base_config=args.base_config,
                ray_address=RAY_ADDRESS,
            )

        elif args.experiment == "lr_opt":
            print("📈 Optimizing learning rate parameters...")
            results = run_learning_rate_optimization()

        elif args.experiment == "arch_opt":
            print("🏗️ Optimizing model architecture...")
            results = run_architecture_optimization()

        elif args.experiment == "eff_opt":
            print("⚡ Optimizing efficiency features (MLA/MoE)...")
            results = run_efficiency_optimization()

        print("\n🎉 Hyperparameter optimization completed successfully!")
        print(f"🔗 View results at: {MLFLOW_URI}")
        print(f"📊 Ray Dashboard: http://<gpu-host>:30268")

        return results

    except Exception as e:
        print(f"\n❌ Optimization failed: {e}")
        import traceback

        traceback.print_exc()
        return None


if __name__ == "__main__":
    main()
