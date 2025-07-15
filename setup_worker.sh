#!/bin/bash
# Setup script for Ray workers

echo "🔧 Setting up Ray worker environment..."

# Ensure Python 3.11 is used
if command -v python3.11 &> /dev/null; then
    alias python=python3.11
    alias python3=python3.11
fi

# Install uv if not present
if ! command -v uv &> /dev/null; then
    echo "📦 Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$PATH"
fi

# Create virtual environment with Python 3.11
if [ -d ".venv" ]; then
    echo "♻️  Using existing virtual environment"
else
    echo "🏗️  Creating virtual environment with Python 3.11..."
    uv venv --python 3.11
fi

# Activate virtual environment
source .venv/bin/activate

# Install dependencies using uv
echo "📚 Installing dependencies with uv..."
uv pip install -r ray_requirements.txt

# Install the project in development mode
echo "🔗 Installing project..."
uv pip install -e .

echo "✅ Worker setup complete!"
