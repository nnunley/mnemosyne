#!/usr/bin/env python3
"""Debug Ray environment and package installation."""

import os
import subprocess
import sys

print("=== RAY ENVIRONMENT DEBUG ===")
print(f"Python executable: {sys.executable}")
print(f"Python version: {sys.version}")
print(f"Working directory: {os.getcwd()}")

print("\n=== PYTHON PATH ===")
for i, path in enumerate(sys.path):
    print(f"{i}: {path}")

print("\n=== DIRECTORY CONTENTS ===")
for item in sorted(os.listdir(".")):
    if os.path.isdir(item):
        print(f"📁 {item}/")
    else:
        print(f"📄 {item}")

print("\n=== SRC DIRECTORY ===")
if os.path.exists("src"):
    for item in sorted(os.listdir("src")):
        if os.path.isdir(f"src/{item}"):
            print(f"📁 src/{item}/")
        else:
            print(f"📄 src/{item}")
else:
    print("❌ src/ directory not found!")

print("\n=== PACKAGE INSTALLATION CHECK ===")
try:
    result = subprocess.run([sys.executable, "-m", "pip", "list"], capture_output=True, text=True)
    print("Installed packages:")
    for line in result.stdout.split("\n"):
        if "mercury-diffusion" in line or "src" in line:
            print(f"  {line}")
except Exception as e:
    print(f"❌ Failed to check pip list: {e}")

print("\n=== IMPORT TESTS ===")
tests = [
    "import src",
    "from src import data",
    "from src.data import exercism_dataset",
    "from src.data.exercism_dataset import ExercismDataset",
]

for test in tests:
    try:
        exec(test)
        print(f"✅ {test}")
    except Exception as e:
        print(f"❌ {test} -> {e}")

print("\n=== SETUP.PY CHECK ===")
if os.path.exists("setup.py"):
    print("✅ setup.py exists")
    try:
        with open("setup.py", "r") as f:
            content = f.read()
            if "find_packages" in content:
                print("✅ setup.py uses find_packages")
            else:
                print("❌ setup.py doesn't use find_packages")
    except Exception as e:
        print(f"❌ Failed to read setup.py: {e}")
else:
    print("❌ setup.py not found!")

print("\n=== END DEBUG ===")
