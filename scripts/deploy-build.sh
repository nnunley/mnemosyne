#!/usr/bin/env bash
# Trigger a Kaniko build in Kubernetes

set -e

# Load cluster configuration
source "$(dirname "$0")/../.env.cluster"

# Set defaults
DOCKERFILE=${DOCKERFILE:-"docker/Dockerfile.ray-worker"}
IMAGE_NAME=${IMAGE_NAME:-"sedd-ray-worker"}
TAG=${TAG:-"latest"}
NAMESPACE=${NAMESPACE:-"builds"}

echo "🚀 Triggering Kaniko build"
echo "========================="
echo ""
echo "📋 Configuration:"
echo "  - Dockerfile: $DOCKERFILE"
echo "  - Image: ${REGISTRY_URL}/${IMAGE_NAME}:${TAG}"
echo "  - Namespace: $NAMESPACE"
echo ""

# Create build context ConfigMap from local files
echo "📦 Creating build context..."

# Create temporary directory for build context
BUILD_DIR=$(mktemp -d)
trap "rm -rf $BUILD_DIR" EXIT

# Copy necessary files
cp -r docker "$BUILD_DIR/"
cp -r training "$BUILD_DIR/" 2>/dev/null || true
cp -r infrastructure "$BUILD_DIR/" 2>/dev/null || true

# Create ConfigMap from Dockerfile
kubectl create configmap ray-worker-dockerfile \
  --from-file=Dockerfile.ray-worker="$BUILD_DIR/docker/Dockerfile.ray-worker" \
  --namespace=$NAMESPACE \
  --dry-run=client -o yaml | kubectl apply -f -

# Create the build job
cat << EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: kaniko-build-$(date +%s)
  namespace: $NAMESPACE
spec:
  backoffLimit: 2
  ttlSecondsAfterFinished: 3600  # Clean up after 1 hour
  template:
    metadata:
      labels:
        app: kaniko-builder
        build: on-demand
    spec:
      serviceAccountName: kaniko-builder
      restartPolicy: Never
      initContainers:
      - name: prepare-context
        image: busybox:latest
        command:
        - /bin/sh
        - -c
        - |
          # Create directory structure
          mkdir -p /workspace/docker
          mkdir -p /workspace/training
          mkdir -p /workspace/infrastructure

          # Copy Dockerfile
          cp /dockerfile/* /workspace/docker/ 2>/dev/null || true

          # Create dummy files if directories are empty
          touch /workspace/training/.keep
          touch /workspace/infrastructure/.keep

          echo "✅ Build context prepared"
          ls -la /workspace/
        volumeMounts:
        - name: workspace
          mountPath: /workspace
        - name: dockerfile
          mountPath: /dockerfile
      containers:
      - name: kaniko
        image: gcr.io/kaniko-project/executor:latest
        args:
        - --context=/workspace
        - --dockerfile=$DOCKERFILE
        - --destination=${REGISTRY_URL}/${IMAGE_NAME}:${TAG}
        - --destination=${REGISTRY_URL}/${IMAGE_NAME}:build-$(date +%Y%m%d-%H%M%S)
        - --cache=true
        - --cache-repo=${REGISTRY_URL}/kaniko-cache
        - --insecure
        - --skip-tls-verify
        - --push-retry=3
        - --log-timestamp
        - --verbosity=info
        volumeMounts:
        - name: workspace
          mountPath: /workspace
        resources:
          requests:
            memory: "1Gi"
            cpu: "1000m"
          limits:
            memory: "4Gi"
            cpu: "2000m"
      volumes:
      - name: workspace
        emptyDir: {}
      - name: dockerfile
        configMap:
          name: ray-worker-dockerfile
EOF

echo ""
echo "⏳ Waiting for build to start..."
sleep 5

# Get the pod name
POD_NAME=$(kubectl get pods -n $NAMESPACE -l app=kaniko-builder,build=on-demand --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1].metadata.name}')

if [ -n "$POD_NAME" ]; then
    echo "📄 Following build logs (pod: $POD_NAME)..."
    echo ""
    kubectl logs -n $NAMESPACE -f $POD_NAME -c kaniko || true

    # Check final status
    STATUS=$(kubectl get pod -n $NAMESPACE $POD_NAME -o jsonpath='{.status.phase}')
    if [ "$STATUS" = "Succeeded" ]; then
        echo ""
        echo "✅ Build completed successfully!"
        echo "🎯 Image pushed to: ${REGISTRY_URL}/${IMAGE_NAME}:${TAG}"
    else
        echo ""
        echo "❌ Build failed with status: $STATUS"
        exit 1
    fi
else
    echo "⚠️  Could not find build pod. Check status with:"
    echo "kubectl get pods -n $NAMESPACE -l app=kaniko-builder"
fi
