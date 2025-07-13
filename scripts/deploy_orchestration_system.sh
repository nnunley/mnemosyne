#!/bin/bash
set -e

# Deploy Code Dataset Orchestration System
# This script deploys the complete orchestration infrastructure to Kubernetes

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "🚀 Deploying Code Dataset Orchestration System"
echo "=============================================="

# Set Kubernetes context
export KUBECONFIG=~/.kube/config-microk8s

# Check if kubectl is working
if ! kubectl get nodes >/dev/null 2>&1; then
    echo "❌ Error: Cannot connect to Kubernetes cluster"
    echo "Make sure MicroK8s is running and KUBECONFIG is set correctly"
    exit 1
fi

echo "✅ Connected to Kubernetes cluster"

# Function to wait for deployment
wait_for_deployment() {
    local namespace=$1
    local deployment=$2
    local timeout=${3:-300}

    echo "⏳ Waiting for $deployment in $namespace to be ready..."
    kubectl wait --namespace=$namespace \
        --for=condition=available \
        --timeout=${timeout}s \
        deployment/$deployment
}

# Function to wait for job completion
wait_for_job() {
    local namespace=$1
    local job=$2
    local timeout=${3:-3600}

    echo "⏳ Waiting for job $job in $namespace to complete..."
    kubectl wait --namespace=$namespace \
        --for=condition=complete \
        --timeout=${timeout}s \
        job/$job
}

# Deploy Ray cluster first (if not already deployed)
echo "📦 Step 1: Ensuring Ray cluster is deployed..."
if ! kubectl get namespace ray-cluster >/dev/null 2>&1; then
    echo "🔧 Ray cluster not found, deploying..."
    "$SCRIPT_DIR/deploy-ray-cluster.sh"
else
    echo "✅ Ray cluster already exists"
fi

# Deploy orchestration infrastructure
echo "📦 Step 2: Deploying orchestration infrastructure..."
cd "$PROJECT_ROOT"

# Deploy CronJob and related resources
kubectl apply -f k8s/code-dataset-orchestration-cronjob.yaml

echo "✅ Orchestration CronJob deployed"

# Deploy monitoring infrastructure
echo "📦 Step 3: Deploying monitoring dashboard..."
kubectl apply -f k8s/orchestration-monitoring-dashboard.yaml

echo "✅ Monitoring dashboard deployed"

# Wait for metrics exporter to be ready
wait_for_deployment "ray-cluster" "orchestration-metrics-exporter"

# Check if we need to build the image
echo "📦 Step 4: Checking container images..."
IMAGE_TAG="localhost:32000/sedd-ray-worker:latest"

# Check if image exists in registry
if ! docker manifest inspect $IMAGE_TAG >/dev/null 2>&1; then
    echo "🔨 Building container image..."
    "$SCRIPT_DIR/kaniko-build.sh"

    # Wait a bit for the build to complete
    sleep 30
else
    echo "✅ Container image already exists"
fi

# Run an initial orchestration (manual job)
echo "📦 Step 5: Running initial dataset orchestration..."
kubectl delete job code-dataset-orchestration-manual -n ray-cluster --ignore-not-found=true

# Apply the manual job
kubectl apply -f - <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: code-dataset-orchestration-manual-$(date +%s)
  namespace: ray-cluster
  labels:
    app: code-dataset-orchestration
    component: data-pipeline
    type: manual
spec:
  backoffLimit: 2
  activeDeadlineSeconds: 21600  # 6 hours maximum runtime
  template:
    metadata:
      labels:
        app: code-dataset-orchestration
        component: data-pipeline
        type: manual
    spec:
      serviceAccountName: code-dataset-orchestration
      restartPolicy: Never
      containers:
      - name: orchestrator
        image: localhost:32000/sedd-ray-worker:latest
        imagePullPolicy: Always
        command:
        - python3
        - /app/scripts/orchestrate_code_dataset.py
        args:
        - --target-size=8.0
        - --max-workers=12
        - --chunk-size=500
        - --quality-threshold=0.7
        - --experiment-name=initial_dataset_orchestration
        - --ray-address=sedd-ray-head-service:10001
        env:
        - name: PYTHONPATH
          value: "/app"
        - name: RAY_ADDRESS
          value: "ray://sedd-ray-head-service:10001"
        - name: MLFLOW_TRACKING_URI
          value: "http://mlflow-server.shared-services.svc.cluster.local:5000"
        - name: AIM_SERVER_URI
          value: "aim://aim-server.aim-tracking.svc.cluster.local:53800"
        - name: S3_ENDPOINT_URL
          value: "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
        - name: AWS_ACCESS_KEY_ID
          value: "admin"
        - name: AWS_SECRET_ACCESS_KEY
          value: "admin_secret"
        resources:
          requests:
            memory: "4Gi"
            cpu: "2000m"
          limits:
            memory: "8Gi"
            cpu: "4000m"
        volumeMounts:
        - name: shared-data
          mountPath: /shared
        - name: orchestration-config
          mountPath: /app/config
          readOnly: true
      volumes:
      - name: shared-data
        persistentVolumeClaim:
          claimName: code-dataset-shared-pvc
      - name: orchestration-config
        configMap:
          name: orchestration-config
EOF

# Get the job name
JOB_NAME=$(kubectl get jobs -n ray-cluster -l type=manual --sort-by=.metadata.creationTimestamp -o name | tail -1 | cut -d'/' -f2)

echo "🚀 Started initial orchestration job: $JOB_NAME"

# Show cluster status
echo "📊 Step 6: Cluster Status Summary"
echo "================================"

echo "📦 Ray Cluster:"
kubectl get pods -n ray-cluster -l app=sedd-ray

echo ""
echo "📊 Orchestration Jobs:"
kubectl get jobs -n ray-cluster -l app=code-dataset-orchestration

echo ""
echo "📈 Monitoring Services:"
kubectl get services -n ray-cluster -l app=orchestration-metrics-exporter

echo ""
echo "⏰ CronJobs:"
kubectl get cronjobs -n ray-cluster

# Get access information
echo ""
echo "🌐 Access Information:"
echo "====================="

# Ray Dashboard
RAY_DASHBOARD_PORT=$(kubectl get service sedd-ray-head-service -n ray-cluster -o jsonpath='{.spec.ports[?(@.name=="dashboard")].nodePort}')
RAY_CLIENT_PORT=$(kubectl get service sedd-ray-head-service -n ray-cluster -o jsonpath='{.spec.ports[?(@.name=="client")].nodePort}')
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

echo "🎯 Ray Dashboard: http://$NODE_IP:$RAY_DASHBOARD_PORT"
echo "🔌 Ray Client: ray://$NODE_IP:$RAY_CLIENT_PORT"

# MLflow
MLFLOW_PORT=$(kubectl get service mlflow-server -n shared-services -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null || echo "N/A")
if [ "$MLFLOW_PORT" != "N/A" ]; then
    echo "📊 MLflow: http://$NODE_IP:$MLFLOW_PORT"
fi

# Aim
AIM_PORT=$(kubectl get service aim-server -n aim-tracking -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null || echo "N/A")
if [ "$AIM_PORT" != "N/A" ]; then
    echo "🎯 Aim Tracking: http://$NODE_IP:$AIM_PORT"
fi

# Metrics
METRICS_PORT=$(kubectl get service orchestration-metrics-service -n ray-cluster -o jsonpath='{.spec.ports[0].port}' 2>/dev/null || echo "N/A")
if [ "$METRICS_PORT" != "N/A" ]; then
    echo "📈 Orchestration Metrics: http://$NODE_IP:$METRICS_PORT/metrics"
fi

echo ""
echo "🎉 Code Dataset Orchestration System deployed successfully!"
echo ""
echo "Next steps:"
echo "1. Monitor the initial orchestration job:"
echo "   kubectl logs -f job/$JOB_NAME -n ray-cluster"
echo ""
echo "2. Check the Ray dashboard for distributed processing:"
echo "   http://$NODE_IP:$RAY_DASHBOARD_PORT"
echo ""
echo "3. Monitor progress in MLflow:"
echo "   http://$NODE_IP:$MLFLOW_PORT"
echo ""
echo "4. The CronJob will run weekly to update the dataset automatically"
echo ""
echo "5. To run training with the orchestrated dataset:"
echo "   python scripts/train_with_orchestrated_dataset.py --config full"
echo ""
echo "6. To manually trigger orchestration:"
echo "   kubectl create job --from=cronjob/code-dataset-orchestration manual-orchestration-\$(date +%s) -n ray-cluster"
echo ""

# Optional: Watch the initial job progress
read -p "📺 Watch the initial orchestration job progress? (y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "👀 Watching job progress (Ctrl+C to exit)..."
    kubectl logs -f job/$JOB_NAME -n ray-cluster
fi
