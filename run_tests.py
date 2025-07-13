#!/usr/bin/env python3
"""
Test runner for Mnemosyne project.

Provides a simple interface to run different test suites with proper reporting.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_command(cmd: list, description: str) -> bool:
    """Run a command and return success status."""
    print(f"\n{'='*60}")
    print(f"🔍 {description}")
    print(f"{'='*60}\n")

    result = subprocess.run(cmd, capture_output=False)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Mnemosyne Test Runner")
    parser.add_argument(
        "--suite",
        choices=["all", "unit", "integration", "fast", "model", "memory", "diffusion"],
        default="all",
        help="Which test suite to run",
    )
    parser.add_argument("--coverage", action="store_true", help="Run with coverage reporting")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--failfast", "-x", action="store_true", help="Stop on first failure")

    args = parser.parse_args()

    # Base pytest command
    cmd = ["python", "-m", "pytest"]

    # Add verbosity
    if args.verbose:
        cmd.append("-vv")
    else:
        cmd.append("-v")

    # Add failfast
    if args.failfast:
        cmd.append("-x")

    # Add coverage
    if args.coverage:
        cmd.extend(["--cov=src", "--cov-report=term-missing", "--cov-report=html"])

    # Select test suite
    success = True

    if args.suite == "all":
        cmd.append("tests/")
        success = run_command(cmd, "Running all tests")

    elif args.suite == "unit":
        cmd.append("tests/unit/")
        success = run_command(cmd, "Running unit tests")

    elif args.suite == "integration":
        cmd.append("tests/integration/")
        success = run_command(cmd, "Running integration tests")

    elif args.suite == "fast":
        cmd.extend(["tests/", "-m", "not slow"])
        success = run_command(cmd, "Running fast tests (excluding slow)")

    elif args.suite == "model":
        cmd.append("tests/unit/test_mnemosyne_model.py")
        success = run_command(cmd, "Running model tests")

    elif args.suite == "memory":
        cmd.append("tests/unit/test_titans_memory.py")
        success = run_command(cmd, "Running memory tests")

    elif args.suite == "diffusion":
        cmd.append("tests/unit/test_discrete_diffusion.py")
        success = run_command(cmd, "Running diffusion tests")

    # Print summary
    print(f"\n{'='*60}")
    if success:
        print("✅ All tests passed!")
    else:
        print("❌ Some tests failed!")
    print(f"{'='*60}\n")

    # Generate coverage report reminder
    if args.coverage and success:
        print("📊 Coverage report generated:")
        print("   - Terminal: See above")
        print("   - HTML: Open htmlcov/index.html in your browser")
        print()

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
