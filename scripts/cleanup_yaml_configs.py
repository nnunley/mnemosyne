#!/usr/bin/env python3
"""
YAML Configuration Cleanup Script

This script analyzes and organizes the k8s/ directory YAML files based on:
1. Working status (verified, experimental, failed)
2. Last modification date
3. Complexity metrics
4. Success indicators
"""

import os
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import yaml


class YAMLAnalyzer:
    def __init__(self, k8s_dir: str = "k8s"):
        self.k8s_dir = Path(k8s_dir)
        self.verified_working = [
            "hybrid-titans-pma-simple.yaml",
            "titans-memory-chunked-training.yaml",
            "mlflow-postgres-config.yaml",
            "scatter-gather-configmap.yaml",
            "ray-cluster-simple.yaml",
        ]
        self.stage_configs = [f"stage{i}-" for i in range(1, 11)]

    def analyze_yaml(self, filepath: Path) -> Dict:
        """Analyze a YAML file for various metrics."""
        with open(filepath, "r") as f:
            content = f.read()

        # Check for critical GPU configuration
        has_gpu_runtime = "runtimeClassName: nvidia" in content
        has_gpu_request = "nvidia.com/gpu:" in content

        # Check for failure indicators
        failure_indicators = ["-fixed-fixed", "-test-test", "-old", "-broken", "backup", "-v2-v2"]
        likely_failed = any(ind in str(filepath.name) for ind in failure_indicators)

        # Check modification date
        mod_time = datetime.fromtimestamp(filepath.stat().st_mtime)
        age_days = (datetime.now() - mod_time).days

        # Complexity score (lines of YAML)
        complexity = len(content.splitlines())

        # Category detection
        category = self.categorize_file(filepath.name, content)

        return {
            "path": filepath,
            "name": filepath.name,
            "has_gpu_runtime": has_gpu_runtime,
            "has_gpu_request": has_gpu_request,
            "likely_failed": likely_failed,
            "age_days": age_days,
            "complexity": complexity,
            "category": category,
            "mod_time": mod_time,
        }

    def categorize_file(self, filename: str, content: str) -> str:
        """Categorize file based on name and content."""
        name_lower = filename.lower()

        # Check if verified working
        if filename in self.verified_working:
            return "production"

        # Check if stage config
        if any(stage in name_lower for stage in self.stage_configs):
            return "stages"

        # Check for specific patterns
        if "rayjob" in name_lower:
            return "rayjobs"
        elif "scatter-gather" in name_lower:
            return "scatter-gather"
        elif "titans" in name_lower:
            return "titans"
        elif "bytedance" in name_lower:
            return "bytedance"
        elif "test" in name_lower or "example" in name_lower:
            return "tests"
        elif "build" in name_lower or "cache" in name_lower:
            return "infrastructure"
        else:
            return "other"

    def generate_report(self) -> None:
        """Generate analysis report of all YAML files."""
        yaml_files = list(self.k8s_dir.glob("*.yaml"))
        print(f"\nAnalyzing {len(yaml_files)} YAML files...\n")

        analyses = []
        for filepath in yaml_files:
            analyses.append(self.analyze_yaml(filepath))

        # Summary statistics
        gpu_configs = [a for a in analyses if a["has_gpu_runtime"]]
        likely_failed = [a for a in analyses if a["likely_failed"]]
        old_configs = [a for a in analyses if a["age_days"] > 30]

        print("📊 SUMMARY STATISTICS")
        print("=" * 50)
        print(f"Total YAML files: {len(analyses)}")
        print(f"GPU-enabled configs: {len(gpu_configs)}")
        print(f"Likely failed: {len(likely_failed)}")
        print(f"Older than 30 days: {len(old_configs)}")
        print()

        # Category breakdown
        categories = {}
        for a in analyses:
            cat = a["category"]
            categories[cat] = categories.get(cat, 0) + 1

        print("📁 CATEGORY BREAKDOWN")
        print("=" * 50)
        for cat, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
            print(f"{cat:20} {count:4} files")
        print()

        # Working GPU configs
        print("✅ VERIFIED GPU CONFIGURATIONS")
        print("=" * 50)
        for a in analyses:
            if a["name"] in self.verified_working and a["has_gpu_runtime"]:
                print(f"✅ {a['name']}")
        print()

        # Recommended for cleanup
        print("🗑️  RECOMMENDED FOR CLEANUP (>30 days, likely failed)")
        print("=" * 50)
        cleanup_candidates = [a for a in analyses if a["age_days"] > 30 and a["likely_failed"]]
        for a in sorted(cleanup_candidates, key=lambda x: x["age_days"], reverse=True)[:20]:
            print(f"❌ {a['name']:50} ({a['age_days']} days old)")

    def create_organized_structure(self, dry_run: bool = True) -> None:
        """Create organized directory structure."""
        dirs = ["production", "experimental", "archived", "templates"]

        if dry_run:
            print("\n🔄 DRY RUN - No files will be moved")
        else:
            print("\n📂 Creating directory structure...")

        for d in dirs:
            dir_path = self.k8s_dir / d
            if not dry_run:
                dir_path.mkdir(exist_ok=True)
            print(f"{'Would create' if dry_run else 'Created'}: {dir_path}")

        # Organize files
        yaml_files = list(self.k8s_dir.glob("*.yaml"))
        moves = []

        for filepath in yaml_files:
            analysis = self.analyze_yaml(filepath)

            # Determine destination
            if analysis["name"] in self.verified_working:
                dest = "production"
            elif analysis["likely_failed"] and analysis["age_days"] > 30:
                dest = "archived"
            elif "template" in analysis["name"] or "example" in analysis["name"]:
                dest = "templates"
            else:
                dest = "experimental"

            if dest:
                moves.append((filepath, self.k8s_dir / dest / filepath.name))

        print(f"\n📦 Would move {len(moves)} files:")
        print("=" * 50)

        # Show sample of moves
        for src, dst in moves[:10]:
            print(f"{src.name} → {dst.parent.name}/")

        if len(moves) > 10:
            print(f"... and {len(moves) - 10} more files")

        if not dry_run:
            print("\n🚀 Moving files...")
            for src, dst in moves:
                shutil.move(str(src), str(dst))
            print(f"✅ Moved {len(moves)} files")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Analyze and organize k8s YAML configs")
    parser.add_argument(
        "--organize", action="store_true", help="Actually move files (default is dry run)"
    )
    parser.add_argument("--k8s-dir", default="k8s", help="Path to k8s directory")

    args = parser.parse_args()

    analyzer = YAMLAnalyzer(args.k8s_dir)

    # Generate report
    analyzer.generate_report()

    # Organize if requested
    analyzer.create_organized_structure(dry_run=not args.organize)

    print("\n💡 TIP: Run with --organize to actually move files")
    print("📚 See docs/YAML_MANAGEMENT_STRATEGY.md for details")


if __name__ == "__main__":
    main()
