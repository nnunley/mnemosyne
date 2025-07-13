#!/usr/bin/env bash
# Run training on Kubernetes Ray cluster

export KUBECONFIG=~/.kube/microk8s-config

echo "🚀 Running Training on Ray Cluster"
echo "=================================="
echo ""

# Copy necessary files to Ray head pod
RAY_HEAD_POD=$(kubectl get pods -n ray-cluster -l app=ray-head -o jsonpath='{.items[0].metadata.name}')

echo "📦 Copying training files to Ray head pod: $RAY_HEAD_POD"
kubectl cp .env ray-cluster/$RAY_HEAD_POD:/tmp/.env
kubectl cp train_distributed.py ray-cluster/$RAY_HEAD_POD:/tmp/train_distributed.py
kubectl cp src/ ray-cluster/$RAY_HEAD_POD:/tmp/src/

# Create a wrapper script that runs on the pod
cat > /tmp/run_training_wrapper.py << 'EOF'
import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv('/tmp/.env')

# Update Ray address to use internal service
os.environ['RAY_ADDRESS'] = 'ray://localhost:10001'

# Add src to path
sys.path.insert(0, '/tmp')

# Import and run the training script
exec(open('/tmp/train_distributed.py').read())
EOF

kubectl cp /tmp/run_training_wrapper.py ray-cluster/$RAY_HEAD_POD:/tmp/run_training_wrapper.py

echo ""
echo "🔍 Checking dependency installation status..."
kubectl exec -n ray-cluster deployment/ray-head -- pip show torch transformers 2>/dev/null | grep "Name:\|Version:" || echo "⏳ Dependencies still installing..."

echo ""
echo "🎯 To run training when dependencies are ready:"
echo "kubectl exec -it -n ray-cluster deployment/ray-head -- python /tmp/run_training_wrapper.py"

echo ""
echo "📊 Monitor progress:"
echo "• Dashboard: http://<gpu-host>:30265"
echo "• Logs: kubectl logs -n ray-cluster deployment/ray-head -f"
echo "• GPU: ssh <user>@<gpu-host> 'watch nvidia-smi'"

echo ""
echo "💡 Quick check if dependencies are ready:"
echo "kubectl exec -n ray-cluster deployment/ray-head -- python -c 'import torch; print(\"PyTorch\", torch.__version__)'"
