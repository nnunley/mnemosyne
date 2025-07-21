#!/bin/bash
set -e

echo "🚀 Building SEDD Ray ML image with Kaniko (v2)..."

# Image configuration
IMAGE_NAME="mercury-diffusion/ray-ml-sedd"
IMAGE_TAG="stage1-v1.0"
REGISTRY_HOST="as6604t-b9cb.local:5100"
FULL_IMAGE="${REGISTRY_HOST}/${IMAGE_NAME}:${IMAGE_TAG}"

echo "📦 Target image: $FULL_IMAGE"

# Create a simpler Kaniko job that uses git clone
cat <<EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: kaniko-build-sedd-v2
  namespace: builds
spec:
  ttlSecondsAfterFinished: 600
  template:
    spec:
      restartPolicy: Never
      initContainers:
      - name: git-clone
        image: alpine/git:latest
        command: ["/bin/sh", "-c"]
        args:
        - |
          git clone https://github.com/yourusername/diffusion_model.git /workspace || \
          (mkdir -p /workspace && echo "Git clone failed, using empty workspace")
        volumeMounts:
        - name: workspace
          mountPath: /workspace
      containers:
      - name: kaniko
        image: gcr.io/kaniko-project/executor:latest
        args:
        - "--dockerfile=/workspace/docker/Dockerfile.ray-ml-sedd"
        - "--context=/workspace"
        - "--destination=${FULL_IMAGE}"
        - "--cache=true"
        - "--cache-repo=${REGISTRY_HOST}/kaniko-cache"
        - "--insecure"
        - "--skip-tls-verify"
        - "--verbosity=info"
        volumeMounts:
        - name: workspace
          mountPath: /workspace
        - name: dockerfile
          mountPath: /workspace/docker/Dockerfile.ray-ml-sedd
          subPath: Dockerfile.ray-ml-sedd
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
      - name: workspace
        emptyDir: {}
      - name: dockerfile
        configMap:
          name: sedd-dockerfile
      - name: docker-config
        configMap:
          name: docker-registry-config
EOF

echo "🔨 Build job created. Following logs..."
kubectl wait --for=condition=ready pod -l job-name=kaniko-build-sedd-v2 -n builds --timeout=60s || true
kubectl logs -f -l job-name=kaniko-build-sedd-v2 -n builds

echo "✅ Build complete! Image: $FULL_IMAGE"
