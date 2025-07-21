#!/usr/bin/env bash
# Build Ray ML image using Kaniko in Kubernetes

set -e

export KUBECONFIG=~/.kube/k3s-workstation-config

# Configuration
DOCKERFILE="docker/ray-ml/Dockerfile"
IMAGE_NAME="ray-ml-sedd"
TAG="latest"
NAMESPACE="builds"
REGISTRY_URL="<nas-host>:5100"  # NAS registry by IP

echo "🚀 Building Ray ML Image with Kaniko"
echo "===================================="
echo ""
echo "📋 Configuration:"
echo "  - Dockerfile: $DOCKERFILE"
echo "  - Image: ${REGISTRY_URL}/${IMAGE_NAME}:${TAG}"
echo "  - Namespace: $NAMESPACE"
echo ""

# Check if Dockerfile exists
if [ ! -f "$DOCKERFILE" ]; then
    echo "❌ Dockerfile not found at $DOCKERFILE"
    exit 1
fi

# Create build context ConfigMap from Dockerfile
echo "📦 Creating build context..."
kubectl create configmap ray-ml-dockerfile \
  --from-file=Dockerfile="$DOCKERFILE" \
  --namespace=$NAMESPACE \
  --dry-run=client -o yaml | kubectl apply -f -

# Create the build job
BUILD_ID=$(date +%s)
cat << EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: kaniko-ray-ml-${BUILD_ID}
  namespace: $NAMESPACE
spec:
  backoffLimit: 2
  ttlSecondsAfterFinished: 3600  # Clean up after 1 hour
  template:
    metadata:
      labels:
        app: kaniko-builder
        build: ray-ml
        build-id: "${BUILD_ID}"
    spec:
      restartPolicy: Never
      containers:
      - name: kaniko
        image: gcr.io/kaniko-project/executor:latest
        args:
        - --context=/workspace
        - --dockerfile=/workspace/Dockerfile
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
        - name: dockerfile
          mountPath: /workspace
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
          limits:
            memory: "8Gi"
            cpu: "4000m"
      volumes:
      - name: dockerfile
        configMap:
          name: ray-ml-dockerfile
EOF

echo ""
echo "⏳ Waiting for build to start..."
sleep 5

# Get the pod name
POD_NAME=$(kubectl get pods -n $NAMESPACE -l app=kaniko-builder,build=ray-ml,build-id=${BUILD_ID} --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1].metadata.name}')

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
        echo "🌐 Registry UI: http://as6604t-b9cb.local:8090"
        echo ""
        echo "🔄 Next steps:"
        echo "1. Update Ray cluster to use the new image"
        echo "2. Deploy training jobs with pre-installed dependencies"
    else
        echo ""
        echo "❌ Build failed with status: $STATUS"
        exit 1
    fi
else
    echo "⚠️  Could not find build pod. Check status with:"
    echo "kubectl get pods -n $NAMESPACE -l app=kaniko-builder,build=ray-ml"
fi
