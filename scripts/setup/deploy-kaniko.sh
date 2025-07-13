#!/usr/bin/env bash
# Deploy Kaniko build infrastructure

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🚀 Deploying Kaniko Build Infrastructure"
echo "======================================="
echo ""

# Set kubeconfig
export KUBECONFIG=~/.kube/microk8s-config

# Create namespace
kubectl create namespace builds --dry-run=client -o yaml | kubectl apply -f -

# Deploy Kaniko infrastructure
kubectl apply -f - <<EOF
apiVersion: v1
kind: ServiceAccount
metadata:
  name: kaniko-builder
  namespace: builds
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: kaniko-builder
  namespace: builds
rules:
- apiGroups: [""]
  resources: ["configmaps"]
  verbs: ["get", "list", "watch", "create", "update", "patch"]
- apiGroups: [""]
  resources: ["secrets"]
  verbs: ["get", "list"]
- apiGroups: ["batch"]
  resources: ["jobs"]
  verbs: ["get", "list", "watch"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: kaniko-builder
  namespace: builds
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: Role
  name: kaniko-builder
subjects:
- kind: ServiceAccount
  name: kaniko-builder
  namespace: builds
---
apiVersion: v1
kind: ConfigMap
metadata:
  name: kaniko-build-config
  namespace: builds
data:
  REGISTRY: "${REGISTRY_URL}"
  CACHE_REPO: "${REGISTRY_URL}/kaniko-cache"
  DEFAULT_TAG: "latest"
---
apiVersion: batch/v1
kind: CronJob
metadata:
  name: scheduled-image-build
  namespace: builds
spec:
  schedule: "0 2 * * *"  # Daily at 2 AM
  successfulJobsHistoryLimit: 3
  failedJobsHistoryLimit: 3
  jobTemplate:
    spec:
      backoffLimit: 2
      template:
        metadata:
          labels:
            app: kaniko-builder
            type: scheduled
        spec:
          serviceAccountName: kaniko-builder
          restartPolicy: Never
          containers:
          - name: kaniko
            image: gcr.io/kaniko-project/executor:latest
            args:
            - --context=dir:///workspace
            - --dockerfile=docker/Dockerfile.ray-worker
            - --destination=${REGISTRY_URL}/sedd-ray-worker:latest
            - --destination=${REGISTRY_URL}/sedd-ray-worker:\$(date +%Y%m%d)
            - --cache=true
            - --cache-repo=${REGISTRY_URL}/kaniko-cache
            - --insecure
            - --skip-tls-verify
            - --push-retry=3
            envFrom:
            - configMapRef:
                name: kaniko-build-config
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
EOF

echo ""
echo "✅ Kaniko infrastructure deployed!"
echo ""
echo "📋 Usage:"
echo ""
echo "1. Manual build:"
echo "   ./scripts/kaniko-build.sh"
echo ""
echo "2. Check scheduled builds:"
echo "   kubectl get cronjob -n builds"
echo ""
echo "3. View build logs:"
echo "   kubectl logs -n builds -l app=kaniko-builder"
echo ""
echo "4. Trigger manual build from CronJob:"
echo "   kubectl create job --from=cronjob/scheduled-image-build manual-build-\$(date +%s) -n builds"
