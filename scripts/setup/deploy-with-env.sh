#!/usr/bin/env bash
# Deploy Ray cluster with environment variable substitution

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🚀 Deploying Ray cluster with environment variables"
echo "================================================"
echo ""
echo "📋 Configuration:"
echo "  - Registry: ${REGISTRY_URL}"
echo "  - Namespace: ${RAY_NAMESPACE}"
echo "  - Image: ${REGISTRY_URL}/sedd-ray-worker:latest"
echo ""

# Create a temporary directory for processed manifests
TEMP_DIR=$(mktemp -d)
trap "rm -rf $TEMP_DIR" EXIT

# Generate manifests with kustomize and substitute environment variables
echo "📝 Generating manifests with environment substitution..."
kubectl kustomize kustomize/base | envsubst > "$TEMP_DIR/manifests.yaml"

# Update image references in the generated manifests
echo "🔄 Updating image references..."
sed -i.bak "s|image: sedd-ray-worker:latest|image: ${REGISTRY_URL}/sedd-ray-worker:latest|g" "$TEMP_DIR/manifests.yaml"
sed -i.bak "s|imagePullPolicy: IfNotPresent|imagePullPolicy: Always|g" "$TEMP_DIR/manifests.yaml"

# Show what will be deployed
echo ""
echo "📋 Images that will be used:"
grep -E "image: .*sedd-ray-worker" "$TEMP_DIR/manifests.yaml" | sort -u

# Apply the manifests
echo ""
echo "📦 Applying manifests..."
kubectl apply -f "$TEMP_DIR/manifests.yaml"

echo ""
echo "✅ Deployment initiated!"
echo ""
echo "🔍 Check deployment status:"
echo "  kubectl get pods -n ${RAY_NAMESPACE}"
echo "  kubectl get svc -n ${RAY_NAMESPACE}"
echo ""
echo "📊 View logs:"
echo "  kubectl logs -n ${RAY_NAMESPACE} -l app=ray-head"
echo "  kubectl logs -n ${RAY_NAMESPACE} -l app=ray-worker-gpu"
