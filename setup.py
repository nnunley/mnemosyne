#!/usr/bin/env python3
"""
Minimal setup.py for Ray cluster deployment
"""

from setuptools import find_packages, setup

setup(
    name="mercury-diffusion",
    version="2.1.0",
    packages=find_packages(),
    package_dir={"": "."},
    python_requires=">=3.11",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "numpy>=1.21.0",
        "pyyaml>=6.0",
        "mlflow",
        "tensorboard>=2.16.0",
    ],
)
