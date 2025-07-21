#!/bin/bash
set -e

echo "🚀 Building SEDD Ray ML image with Kaniko..."

# Image configuration
IMAGE_NAME="mercury-diffusion/ray-ml-sedd"
IMAGE_TAG="stage1-v1.0"
REGISTRY_HOST="as6604t-b9cb.local:5100"
FULL_IMAGE="${REGISTRY_HOST}/${IMAGE_NAME}:${IMAGE_TAG}"

echo "📦 Target image: $FULL_IMAGE"

# Create build context
BUILD_DIR=$(mktemp -d)
echo "📁 Creating build context in $BUILD_DIR"

# Copy necessary files
cp -r /home/user/development/diffusion_model/docker/Dockerfile.ray-ml-sedd $BUILD_DIR/Dockerfile
cp -r /home/user/development/diffusion_model/src $BUILD_DIR/
cp -r /home/user/development/diffusion_model/configs $BUILD_DIR/
cp /home/user/development/diffusion_model/train.py $BUILD_DIR/
cp /home/user/development/diffusion_model/setup.py $BUILD_DIR/

# Create tar archive
cd $BUILD_DIR
tar -czf /tmp/build-context.tar.gz .
cd -

echo "📤 Uploading build context..."

# Create Kaniko build job
cat <<EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: kaniko-build-sedd-$(date +%s)
  namespace: builds
spec:
  ttlSecondsAfterFinished: 600
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: kaniko
        image: gcr.io/kaniko-project/executor:latest
        args:
        - "--dockerfile=/workspace/Dockerfile"
        - "--context=tar://stdin"
        - "--destination=${FULL_IMAGE}"
        - "--cache=true"
        - "--cache-repo=${REGISTRY_HOST}/kaniko-cache"
        - "--insecure"
        - "--skip-tls-verify"
        - "--verbosity=info"
        stdin: true
        stdinOnce: true
        volumeMounts:
        - name: docker-config
          mountPath: /kaniko/.docker/
        resources:
          requests:
            memory: "4Gi"
            cpu: "2"
          limits:
            memory: "8Gi"
            cpu: "4"
      volumes:
      - name: docker-config
        configMap:
          name: docker-registry-config
EOF

# Wait for job to be created
sleep 2

# Get the job pod
JOB_POD=$(kubectl get pods -n builds --selector=job-name -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || echo "")

if [ -z "$JOB_POD" ]; then
    echo "⏳ Waiting for build pod..."
    sleep 5
    JOB_POD=$(kubectl get pods -n builds --selector=job-name -o jsonpath='{.items[0].metadata.name}')
fi

echo "📦 Streaming build context to pod: $JOB_POD"
cat /tmp/build-context.tar.gz | kubectl exec -i -n builds $JOB_POD -- sh -c "cat > /workspace/context.tar.gz && cd /workspace && tar -xzf context.tar.gz"

echo "🔨 Build started. Following logs..."
kubectl logs -f -n builds $JOB_POD

# Cleanup
rm -rf $BUILD_DIR
rm -f /tmp/build-context.tar.gz

echo "✅ Build complete! Image: $FULL_IMAGE"
echo ""
echo "📝 To update the Ray cluster with this image:"
echo "kubectl set image deployment/sedd-ray-cluster-head ray-head=$FULL_IMAGE -n ray-cluster"
echo "kubectl set image deployment/sedd-ray-cluster-gpu-workers ray-worker=$FULL_IMAGE -n ray-cluster"
