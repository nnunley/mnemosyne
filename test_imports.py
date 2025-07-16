#!/usr/bin/env python3
"""Test script to verify imports work correctly in Ray environment."""

import sys
import os

print("Python path:")
for p in sys.path:
    print(f"  {p}")

print("\nCurrent working directory:")
print(f"  {os.getcwd()}")

print("\nDirectory contents:")
for item in os.listdir("."):
    print(f"  {item}")

# Check if src directory exists
if os.path.exists("src"):
    print("\nsrc/ directory contents:")
    for item in os.listdir("src"):
        print(f"  {item}")
        
# Check if setup.py exists
if os.path.exists("setup.py"):
    print("\nsetup.py exists")
    with open("setup.py", "r") as f:
        print("First few lines:")
        for i, line in enumerate(f):
            if i < 10:
                print(f"  {line.rstrip()}")

# Try importing
print("\nTrying imports...")
try:
    import src
    print("✓ import src successful")
except ImportError as e:
    print(f"✗ import src failed: {e}")

try:
    from src.data import exercism_dataset
    print("✓ from src.data import exercism_dataset successful")
except ImportError as e:
    print(f"✗ from src.data import exercism_dataset failed: {e}")

try:
    from src.data.exercism_dataset import ExercismDataset
    print("✓ from src.data.exercism_dataset import ExercismDataset successful")
except ImportError as e:
    print(f"✗ from src.data.exercism_dataset import ExercismDataset failed: {e}")

print("\nDone!")