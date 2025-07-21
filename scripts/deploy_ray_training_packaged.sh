#!/bin/bash
"""
Deploy Ray Training with Proper Code Packaging

This script fixes the module import issues by using the new ray_training.py
module that properly packages the source code for Ray workers.
"""

set -e

echo "🚀 Deploying Ray Training with Code Packaging..."
echo "=============================================="

# Configuration
TIMESTAMP=$(date +%Y%m%d-%H%M%S)
CONFIG_FILE="configs/stage1_smollm_schedule.yaml.j2"
STEPS=${1:-50000}
WORKERS=${2:-1}

echo "📊 Configuration:"
echo "  Config: $CONFIG_FILE"
echo "  Steps: $STEPS"
echo "  Workers: $WORKERS"
echo "  Timestamp: $TIMESTAMP"
echo ""

# Submit Ray job using the new packaged training script
echo "🎯 Submitting Ray job with proper packaging..."

kubectl exec sedd-ray-cluster-deps-head-2pc2r -n ray-cluster -- bash -c "
cd /home/ray
export PYTHONPATH=/home/ray:\$PYTHONPATH

echo '🔄 Installing project in development mode...'
pip install -e . --quiet

echo '🎯 Starting Ray training with proper packaging...'
python ray_training.py \\
    --config=$CONFIG_FILE \\
    --workers=$WORKERS \\
    --steps=$STEPS
"

echo ""
echo "✅ Ray training deployment completed!"
echo "📊 Check the Ray dashboard for progress: http://<gpu-host>:31011"
