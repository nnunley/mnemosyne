#!/usr/bin/env python3
"""
Set stable experiment names in configuration files
"""

import argparse
import os
from pathlib import Path

import yaml


def load_experiment_names():
    """Load experiment name mappings"""
    config_path = Path(__file__).parent.parent / "configs" / "experiment_names.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def update_config_experiment_name(config_path, experiment_name):
    """Update experiment name in a config file"""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if "experiment" not in config:
        config["experiment"] = {}

    config["experiment"]["name"] = experiment_name

    # Also update MLflow experiment name if present
    if "logging" in config and "mlflow" in config["logging"]:
        config["logging"]["mlflow"]["experiment_name"] = experiment_name

    # Update Aim experiment name if present
    if "logging" in config and "aim" in config["logging"]:
        config["logging"]["aim"]["experiment"] = experiment_name

    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"✅ Updated {config_path} with experiment name: {experiment_name}")


def main():
    parser = argparse.ArgumentParser(description="Set stable experiment names")
    parser.add_argument("config", help="Config file to update")
    parser.add_argument("--name", help="Experiment name to set")
    parser.add_argument("--prod", action="store_true", help="Use production name")
    parser.add_argument("--dev", action="store_true", help="Use development name (default)")

    args = parser.parse_args()

    exp_names = load_experiment_names()

    # Determine experiment name
    if args.name:
        experiment_name = args.name
    elif args.prod:
        # Try to infer production name from config filename
        config_name = Path(args.config).stem
        if "bytedance" in config_name:
            experiment_name = exp_names["production"]["sedd_bytedance_pma"]
        elif "smollm3" in config_name:
            experiment_name = exp_names["production"]["sedd_smollm3_staged"]
        elif "exercism" in config_name:
            experiment_name = exp_names["production"]["sedd_exercism"]
        else:
            experiment_name = exp_names["production"]["sedd_mercury_production"]
    else:
        experiment_name = exp_names["development"]["sedd_dev"]

    # Update the config
    update_config_experiment_name(args.config, experiment_name)


if __name__ == "__main__":
    main()
