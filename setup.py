#!/usr/bin/env python3
"""
Setup script for SEDD Diffusion Model project.

Enables proper packaging for Ray distributed training.
"""

from pathlib import Path

from setuptools import find_packages, setup

# Read README
readme_path = Path(__file__).parent / "README.md"
long_description = readme_path.read_text() if readme_path.exists() else ""

# Read requirements
requirements = [
    "torch>=2.0.0",
    "transformers>=4.30.0",
    "datasets>=2.10.0",
    "mlflow>=2.5.0",
    "jinja2>=3.0.0",
    "pydantic>=2.0.0",
    "numpy>=1.20.0",
    "ray[train]>=2.47.0",
    "pyyaml>=6.0",
    "tqdm>=4.64.0",
    "scipy>=1.9.0",
    "scikit-learn>=1.1.0",
]

setup(
    name="sedd-diffusion-model",
    version="0.1.0",
    description="Score Entropy Discrete Diffusion with Mercury, Titans, and ByteDance integration",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="SEDD Research Team",
    python_requires=">=3.9",
    packages=find_packages(),
    install_requires=requirements,
    extras_require={
        "dev": ["pytest>=7.0.0", "black>=22.0.0", "flake8>=5.0.0", "mypy>=0.991"],
        "gpu": ["torch>=2.0.0"],
    },
    entry_points={
        "console_scripts": [
            "sedd-train=train:main",
            "sedd-ray-train=ray_training:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    package_data={
        "": ["*.yaml", "*.yml", "*.j2", "*.md", "*.txt"],
    },
    include_package_data=True,
    zip_safe=False,
)
