#!/usr/bin/env python3
"""
Consolidated SEDD Test Suite

Main entry point for running all SEDD tests in organized categories.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from tests.base_test import run_test_suite
from tests.test_enhanced_sedd import TEST_CLASSES as ENHANCED_SEDD_CLASSES

# Import other organized test suites
try:
    from tests.infrastructure.test_ray_setup import TestRaySetup
    from tests.integration.test_training_pipeline import TestTrainingPipeline
    from tests.unit.test_discrete_diffusion import TestDiscreteDiffusion
    from tests.unit.test_mnemosyne_model import TestMnemosyneModel
    from tests.unit.test_sedd_implementation import TestSEDDImplementation

    UNIT_TEST_CLASSES = [TestSEDDImplementation, TestDiscreteDiffusion, TestMnemosyneModel]
    INTEGRATION_TEST_CLASSES = [TestTrainingPipeline]
    INFRASTRUCTURE_TEST_CLASSES = [TestRaySetup]
except ImportError as e:
    print(f"Warning: Some test modules not available: {e}")
    UNIT_TEST_CLASSES = []
    INTEGRATION_TEST_CLASSES = []
    INFRASTRUCTURE_TEST_CLASSES = []

# Organized test suites
TEST_SUITES = {
    "enhanced_sedd": {
        "description": "Enhanced SEDD implementation tests (DRY refactored)",
        "classes": ENHANCED_SEDD_CLASSES,
    },
    "unit": {"description": "Unit tests for core components", "classes": UNIT_TEST_CLASSES},
    "integration": {
        "description": "Integration tests for complete workflows",
        "classes": INTEGRATION_TEST_CLASSES,
    },
    "infrastructure": {
        "description": "Infrastructure tests (Ray, storage, etc.)",
        "classes": INFRASTRUCTURE_TEST_CLASSES,
    },
    "all": {
        "description": "All test suites",
        "classes": (
            ENHANCED_SEDD_CLASSES
            + UNIT_TEST_CLASSES
            + INTEGRATION_TEST_CLASSES
            + INFRASTRUCTURE_TEST_CLASSES
        ),
    },
}


def main():
    """Main test runner with suite selection."""
    parser = argparse.ArgumentParser(
        description="Run SEDD test suites",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Available test suites:
{chr(10).join(f"  {name}: {info['description']}" for name, info in TEST_SUITES.items())}

Examples:
  python tests/test_suite.py enhanced_sedd --quick
  python tests/test_suite.py all --verbose
  python tests/test_suite.py unit infrastructure
        """,
    )

    parser.add_argument(
        "suites", nargs="+", choices=list(TEST_SUITES.keys()), help="Test suites to run"
    )
    parser.add_argument(
        "--quick", action="store_true", help="Run quick tests only (smaller parameters)"
    )
    parser.add_argument("--verbose", "-v", action="count", default=1, help="Increase verbosity")

    args = parser.parse_args()

    # Collect test classes from selected suites
    test_classes = []
    for suite_name in args.suites:
        suite_classes = TEST_SUITES[suite_name]["classes"]
        test_classes.extend(suite_classes)
        print(f"📋 Including {suite_name}: {len(suite_classes)} test classes")

    # Remove duplicates while preserving order
    seen = set()
    unique_classes = []
    for cls in test_classes:
        if cls not in seen:
            seen.add(cls)
            unique_classes.append(cls)

    print(f"\n🧪 Running {len(unique_classes)} test classes total")

    # Run the consolidated test suite
    success = run_test_suite(unique_classes, verbosity=args.verbose, quick_mode=args.quick)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
