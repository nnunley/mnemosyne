#!/usr/bin/env bash
# Troubleshoot deployment issues

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🔍 Troubleshooting Ray Cluster Deployment"
echo "========================================"
echo ""

# Check registry
echo "1️⃣ Registry Status:"
echo "-------------------"
ssh "${LINUX_SSH}" "microk8s status | grep registry || echo 'Registry addon not found'"
echo ""
echo "Registry endpoint test:"
curl -s "http://${REGISTRY_URL}/v2/" && echo "✅ Registry accessible" || echo "❌ Registry not accessible"
echo ""

# Check images
echo "2️⃣ Images in Registry:"
echo "---------------------"
curl -s "http://${REGISTRY_URL}/v2/_catalog" | jq . 2>/dev/null || echo "Failed to list catalog"
echo ""

# Check MicroK8s images
echo "3️⃣ Images in MicroK8s:"
echo "---------------------"
ssh "${LINUX_SSH}" "sudo microk8s ctr images ls | grep sedd || echo 'No sedd images found'"
echo ""

# Check pods
echo "4️⃣ Pod Status:"
echo "--------------"
kubectl get pods -n ${RAY_NAMESPACE} -o wide
echo ""

# Check pod events
echo "5️⃣ Recent Events:"
echo "----------------"
kubectl get events -n ${RAY_NAMESPACE} --sort-by='.lastTimestamp' | tail -20
echo ""

# Check failed pods
echo "6️⃣ Failed Pod Details:"
echo "---------------------"
for pod in $(kubectl get pods -n ${RAY_NAMESPACE} -o name | grep -v Running); do
    echo "Pod: $pod"
    kubectl describe $pod -n ${RAY_NAMESPACE} | grep -A10 -E "Events:|Status:|Reason:|Message:"
    echo "---"
done

# Check image pull errors
echo "7️⃣ Image Pull Issues:"
echo "--------------------"
kubectl get pods -n ${RAY_NAMESPACE} -o json | jq -r '.items[] | select(.status.containerStatuses[]?.state.waiting.reason == "ImagePullBackOff" or .status.containerStatuses[]?.state.waiting.reason == "ErrImagePull") | .metadata.name + ": " + .status.containerStatuses[].state.waiting.message'

# Check node resources
echo ""
echo "8️⃣ Node Resources:"
echo "-----------------"
kubectl top nodes 2>/dev/null || echo "Metrics server not available"

# Check logs
echo ""
echo "9️⃣ Container Logs (last 20 lines):"
echo "--------------------------------"
for pod in $(kubectl get pods -n ${RAY_NAMESPACE} -o name); do
    echo "=== $pod ==="
    kubectl logs $pod -n ${RAY_NAMESPACE} --tail=20 2>/dev/null || echo "No logs available"
    echo ""
done

echo "🔧 Common Fixes:"
echo "---------------"
echo "1. Registry not accessible: ssh ${LINUX_SSH} 'sudo microk8s enable registry'"
echo "2. Image not found: ./scripts/setup/build-and-push-with-img.sh"
echo "3. Image pull errors: Check registry URL in manifests matches ${REGISTRY_URL}"
echo "4. Pod crashes: Check logs above for Python/Ray errors"
