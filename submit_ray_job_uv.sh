#!/bin/bash
# Submit SEDD training job to Ray cluster using uv for dependency management

set -e

# Load environment variables from .env file if it exists
if [ -f .env ]; then
    set -a  # Automatically export variables
    source <(cat .env | grep -v '^#' | grep -v '^$')
    set +a  # Stop automatically exporting
fi

# Configuration from environment variables with fallbacks
CONFIG_FILE="${1:-configs/sedd_7hr_training.yaml}"
RAY_ADDRESS="${RAY_DASHBOARD_URL:-${RAY_ADDRESS:-http://<gpu-host>:31265}}"
JOB_NAME="sedd_training_$(date +%Y%m%d_%H%M%S)"

echo "🚀 Submitting SEDD training job to Ray cluster"
echo "📦 Using uv for dependency management"
echo "📡 Ray dashboard: $RAY_ADDRESS"
echo "📁 Config: $CONFIG_FILE"

# Create a requirements file from pyproject.toml
echo "📋 Generating requirements from pyproject.toml..."
cat > ray_requirements.txt << 'EOF'
# Core dependencies from pyproject.toml
torch>=2.0.0
numpy>=1.21.0
matplotlib>=3.7.0
seaborn>=0.12.0
datasets>=2.12.0
transformers>=4.30.0
tokenizers>=0.13.0
optuna>=4.4.0
ray==2.47.0
tree-sitter>=0.23.2
tree-sitter-python>=0.23.6
pyyaml>=6.0
boto3>=1.28.0
python-dotenv>=1.0.0
wandb>=0.18.0
tensorboard>=2.16.0
mlflow
EOF

# Create runtime environment configuration
cat > ray_runtime_env.yaml << EOF
python: "3.11"
pip: ray_requirements.txt
env_vars:
  TOKENIZERS_PARALLELISM: "false"
  PYTHONUNBUFFERED: "1"
  # Add PYTHONPATH to ensure src modules are found
  PYTHONPATH: "."
excludes:
  - "__pycache__"
  - "*.pyc"
  - ".git"
  - ".pytest_cache"
  - "logs/"
  - "checkpoints/"
  - "*.egg-info"
EOF

# Create a setup script that will run on the cluster
cat > setup_worker.sh << 'EOF'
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
EOF

chmod +x setup_worker.sh

# Submit the job with proper runtime environment
echo "📤 Submitting job to Ray cluster..."

ray job submit \
    --address "$RAY_ADDRESS" \
    --runtime-env-json "{
        \"working_dir\": \".\",
        \"pip\": [
            \"-e .\",
            \"torch>=2.0.0\",
            \"transformers>=4.30.0\",
            \"numpy>=1.21.0\",
            \"scipy>=1.10.0\",
            \"pyyaml>=6.0\",
            \"mlflow>=2.0.0\",
            \"datasets>=2.12.0\",
            \"tqdm>=4.65.0\",
            \"tensorboard>=2.16.0\"
        ],
        \"env_vars\": {
            \"TOKENIZERS_PARALLELISM\": \"false\",
            \"PYTHONUNBUFFERED\": \"1\"
        },
        \"excludes\": [
            \"__pycache__\",
            \"*.pyc\",
            \".git\",
            \".pytest_cache\",
            \"logs/\",
            \"checkpoints/\",
            \"*.egg-info\",
            \".venv/\",
            \"docs/\",
            \"tests/\",
            \"*.md\",
            \"temp_diffucoder/\"
        ]
    }" \
    --job-id "$JOB_NAME" \
    -- python train.py --mode=ray --config="$CONFIG_FILE"

echo ""
echo "📊 Job submitted with ID: $JOB_NAME"
echo ""
echo "🔍 To monitor job:"
echo "  ray job status $JOB_NAME"
echo "  ray job logs $JOB_NAME --follow"
echo ""
echo "🛑 To stop job:"
echo "  ray job stop $JOB_NAME"
echo ""
echo "📈 Ray dashboard: $RAY_ADDRESS"

# Cleanup temporary files
rm -f ray_requirements.txt ray_runtime_env.yaml setup_worker.sh
