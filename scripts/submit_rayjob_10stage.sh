#!/bin/bash
# Submit 10-Stage Training as RayJob
# ==================================

echo "🚀 Submitting 10-Stage Training to Ray Cluster"
echo "=============================================="
echo "Configuration:"
echo "  - Stages: 1-10 (Full suite)"
echo "  - ByteDance PMA: Enabled"
echo "  - Perplexity Monitor: Enabled (15% threshold)"
echo "  - Working Dir: /home/ndn/development/diffusion_model"
echo "=============================================="

# Clean up any old jobs
echo -e "\n🧹 Cleaning up old jobs..."
kubectl delete job single-10stage-experiment -n ray-cluster 2>/dev/null || true
kubectl delete job single-10stage-minimal -n ray-cluster 2>/dev/null || true

# Check Ray cluster status
echo -e "\n📊 Ray cluster status:"
kubectl get raycluster -n ray-cluster
kubectl get pods -n ray-cluster | grep ray-cluster

# Submit the RayJob
echo -e "\n📤 Submitting RayJob..."
kubectl apply -f k8s/rayjob-10stage-clean.yaml

# Wait for job to be created
sleep 3

# Get job status
echo -e "\n📋 RayJob status:"
kubectl get rayjob rayjob-10stage-clean -n ray-cluster

# Get the submitter pod
SUBMITTER_POD=$(kubectl get pods -n ray-cluster -l app=rayjob-10stage-submitter -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)

if [ -n "$SUBMITTER_POD" ]; then
    echo -e "\n📝 Submitter pod: $SUBMITTER_POD"
    echo "Waiting for submission..."
    
    # Wait for submitter to complete
    kubectl wait --for=condition=Ready pod/$SUBMITTER_POD -n ray-cluster --timeout=30s 2>/dev/null || true
    
    # Check submitter logs
    echo -e "\n📜 Submitter logs:"
    kubectl logs $SUBMITTER_POD -n ray-cluster | tail -20
fi

# Monitor the job
echo -e "\n🔍 Monitoring RayJob..."
echo "Commands to monitor:"
echo "  kubectl get rayjob rayjob-10stage-clean -n ray-cluster -w"
echo "  kubectl describe rayjob rayjob-10stage-clean -n ray-cluster"
echo "  kubectl logs -l ray.io/job-name=rayjob-10stage-clean -n ray-cluster"

# Follow job status
kubectl get rayjob rayjob-10stage-clean -n ray-cluster -w