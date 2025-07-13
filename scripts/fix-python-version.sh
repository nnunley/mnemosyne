#!/bin/bash
# Fix Python version mismatch by rebuilding Ray cluster with Python 3.13

set -e

echo "🔧 Fixing Python Version Mismatch"
echo "================================="
echo ""
echo "Current situation:"
echo "- Ray cluster: Python 3.11"
echo "- Local environment: Python 3.13"
echo ""

# Option 1: Create Ray image with Python 3.13
cat > /tmp/Dockerfile.ray-py313 << 'EOF'
FROM python:3.13-slim

# Install Ray and dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Ray
RUN pip install --no-cache-dir \
    ray[default]==2.47.1 \
    torch \
    numpy \
    mlflow>=3.0 \
    python-dotenv

# Ray needs this for the dashboard
RUN pip install --no-cache-dir \
    aiohttp \
    grpcio

WORKDIR /app

# Copy any local code if needed
COPY . /app/

ENV PYTHONPATH=/app
ENV RAY_DISABLE_IMPORT_WARNING=1

# Default command for head node
CMD ["ray", "start", "--head", "--dashboard-host=0.0.0.0", "--block"]
EOF

echo "📦 Option 1: Build custom Ray image with Python 3.13"
echo "This requires building and pushing to registry:"
echo ""
echo "docker build -f /tmp/Dockerfile.ray-py313 -t localhost:32000/ray:2.47.1-py313 ."
echo "docker push localhost:32000/ray:2.47.1-py313"
echo ""

echo "🐍 Option 2: Use pyenv to switch local Python to 3.11"
echo "Commands to run:"
echo ""
echo "# Install Python 3.11"
echo "pyenv install 3.11.11"
echo "pyenv local 3.11.11"
echo ""
echo "# Create new virtual environment"
echo "python -m venv .venv-py311"
echo "source .venv-py311/bin/activate"
echo "pip install -r requirements.txt"
echo ""

echo "📝 Option 3: Update Ray deployment to use Python 3.13 image"
echo "Edit kustomize/overlays/prod/ray-cluster-direct.yaml:"
echo "Change: image: rayproject/ray:2.47.1-py311"
echo "To: image: python:3.13-slim (with custom startup)"
echo ""

# Create a requirements file for consistency
cat > requirements-ray.txt << 'EOF'
ray[default]==2.47.1
torch>=2.0.0
numpy>=1.24.0
mlflow>=3.0.0
optuna>=3.0.0
python-dotenv>=1.0.0
transformers>=4.30.0
datasets>=2.14.0
accelerate>=0.20.0
tensorboard>=2.13.0
scikit-learn>=1.3.0
pandas>=2.0.0
matplotlib>=3.7.0
scipy>=1.10.0
psutil>=5.9.0
boto3>=1.26.0
EOF

echo "📋 Created requirements-ray.txt for consistent dependencies"
echo ""
echo "🎯 Recommendation: Option 2 (use Python 3.11 locally)"
echo "This is the fastest way to get Ray distributed training working."
