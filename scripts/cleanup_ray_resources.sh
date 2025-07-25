#!/bin/bash
# Cleanup Ray Cluster Resources Script
# =====================================

echo "🧹 Starting Ray cluster resource cleanup..."
echo "=========================================="

# Delete pending parallel experiment jobs
echo "📋 Checking for pending jobs..."
kubectl get jobs -n ray-cluster

echo -e "\n❌ Deleting parallel experiment jobs..."
kubectl delete job parallel-experiments-bytedance-pma -n ray-cluster 2>/dev/null || echo "  Job not found"

# Check for other completed or failed jobs
echo -e "\n🔍 Looking for completed/failed jobs to clean up..."
kubectl delete jobs -n ray-cluster --field-selector status.successful=1 2>/dev/null || echo "  No completed jobs"
kubectl delete jobs -n ray-cluster --field-selector status.successful=0 2>/dev/null || echo "  No failed jobs"

# Clean up completed pods
echo -e "\n🗑️  Cleaning up completed pods..."
kubectl delete pods -n ray-cluster --field-selector=status.phase==Succeeded 2>/dev/null || echo "  No succeeded pods"
kubectl delete pods -n ray-cluster --field-selector=status.phase==Failed 2>/dev/null || echo "  No failed pods"

# Check Ray jobs
echo -e "\n📊 Checking RayJobs..."
kubectl get rayjobs -n ray-cluster

# Clean up completed RayJobs (optional - uncomment if needed)
# echo -e "\n🧹 Cleaning completed RayJobs..."
# kubectl delete rayjobs -n ray-cluster --field-selector=status.jobStatus=SUCCEEDED 2>/dev/null || echo "  No completed RayJobs"

# Show current resource usage
echo -e "\n📈 Current resource allocation:"
kubectl describe nodes | grep -A 10 "Allocated resources"

echo -e "\n🖥️  GPU allocation:"
kubectl get pods -A -o custom-columns=NAMESPACE:.metadata.namespace,NAME:.metadata.name,GPUS:.spec.containers[*].resources.requests."nvidia\.com/gpu" | grep -v "<none>" | grep -v "GPUS"

echo -e "\n✅ Cleanup complete!"
echo "=========================================="

# Show what's still running
echo -e "\n📋 Current Ray cluster pods:"
kubectl get pods -n ray-cluster -o wide

echo -e "\n💡 Resources should now be available for new experiments"
