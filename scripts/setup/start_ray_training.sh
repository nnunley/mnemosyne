#!/usr/bin/env bash
# Start training on Ray cluster

export KUBECONFIG=~/.kube/microk8s-config

echo "🚀 Starting Distributed Training on Ray"
echo "======================================"
echo ""

# Check cluster status
echo "📊 Cluster Status:"
kubectl exec -n ray-cluster deployment/ray-head -- ray status | grep -E "(CPU|GPU|memory)"

echo ""
echo "🎯 Options to run training:"
echo ""

echo "1️⃣ Submit training job to Ray cluster:"
echo "RAY_ADDRESS='http://<gpu-host>:30001' python train_distributed.py"
echo ""

echo "2️⃣ Run training inside Ray head pod:"
echo "kubectl exec -it -n ray-cluster deployment/ray-head -- python /app/train_distributed.py"
echo ""

echo "3️⃣ Copy training script and run:"
cat > /tmp/test_ray.py << 'EOF'
import ray
import torch

# Connect to Ray cluster
ray.init("ray://localhost:10001")

# Check resources
print("Ray cluster resources:")
print(ray.cluster_resources())

# Test GPU access
@ray.remote(num_gpus=1)
def test_gpu():
    import torch
    return {
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU"
    }

# Run test
result = ray.get(test_gpu.remote())
print("\nGPU Test Result:", result)

ray.shutdown()
EOF

echo "kubectl cp /tmp/test_ray.py ray-cluster/$(kubectl get pods -n ray-cluster -l app=ray-head -o jsonpath='{.items[0].metadata.name}'):/tmp/"
echo "kubectl exec -it -n ray-cluster deployment/ray-head -- python /tmp/test_ray.py"
echo ""

echo "📊 Monitor training:"
echo "• Dashboard: http://<gpu-host>:30265"
echo "• Logs: kubectl logs -n ray-cluster deployment/ray-head -f"
echo "• GPU: ssh <user>@<gpu-host> 'watch nvidia-smi'"
