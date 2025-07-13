#!/usr/bin/env python3
"""
Simple runner script for multilingual dataset creation with example configurations.
"""

import argparse
import asyncio
import sys
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.create_multilingual_dataset import MultilingualCodeDatasetCreator


async def run_example_creation():
    """Run dataset creation with example settings."""
    print("Creating multilingual code dataset with example configuration...")

    # Create with default configuration
    creator = MultilingualCodeDatasetCreator("configs/multilingual_dataset.yaml")
    output_path = await creator.create_dataset()

    print(f"\n✅ Dataset creation completed!")
    print(f"📁 Output directory: {output_path}")
    print(f"📊 Language distribution: {dict(creator.language_distribution)}")

    # Print some example training pairs
    print("\n📝 Example training pairs:")
    example_file = Path(output_path) / "train.jsonl"
    if example_file.exists():
        with open(example_file, "r") as f:
            for i, line in enumerate(f):
                if i >= 3:  # Show first 3 examples
                    break
                import json

                pair = json.loads(line)
                print(f"\n--- Example {i+1}: {pair['task_type']} ---")
                print(f"Source: {pair['source_lang']} -> Target: {pair['target_lang']}")
                print(f"Difficulty: {pair['difficulty']}")
                print(f"Input (first 200 chars): {pair['input_text'][:200]}...")
                print(f"Target (first 200 chars): {pair['target_text'][:200]}...")


async def run_quick_demo():
    """Run a quick demo with minimal data for testing."""
    print("Creating quick demo dataset...")

    # Override configuration for quick demo
    config_override = {
        "datasets": {
            "learn_x": {"enabled": True, "languages": ["python", "java"]},
            "rosetta_code": {"enabled": False, "max_examples": 0},
            "custom_code": {"enabled": False},
        },
        "task_generation": {
            "cross_language_pairs": {"enabled": True, "sampling_rate": 0.5},
            "style_transformations": {"enabled": True, "sampling_rate": 0.3},
            "documentation_tasks": {"enabled": True, "sampling_rate": 0.4},
            "optimization_tasks": {"enabled": False},
        },
        "output": {"max_examples_per_language": 50, "output_dir": "data/multilingual_code_demo"},
    }

    # Create temporary config
    import tempfile

    import yaml

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config_override, f)
        temp_config = f.name

    try:
        creator = MultilingualCodeDatasetCreator(temp_config)
        output_path = await creator.create_dataset()
        print(f"✅ Demo dataset created at: {output_path}")
    finally:
        Path(temp_config).unlink()


def main():
    """Main CLI interface."""
    parser = argparse.ArgumentParser(description="Create multilingual code datasets")
    parser.add_argument(
        "--mode",
        choices=["full", "demo"],
        default="demo",
        help="Creation mode: full dataset or quick demo",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/multilingual_dataset.yaml",
        help="Configuration file path",
    )

    args = parser.parse_args()

    if args.mode == "demo":
        print("🚀 Running quick demo mode...")
        asyncio.run(run_quick_demo())
    else:
        print("🚀 Running full dataset creation...")
        asyncio.run(run_example_creation())


if __name__ == "__main__":
    main()
