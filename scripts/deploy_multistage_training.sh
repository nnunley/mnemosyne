#!/bin/bash
set -e

echo "🚀 Deploying Multi-Stage Training to Ray Cluster"

# Check if Ray cluster is ready
echo "📊 Checking Ray cluster status..."
kubectl get raycluster sedd-ray-cluster -n ray-cluster -o jsonpath='{.status.state}' || {
    echo "❌ Ray cluster not found. Please deploy the cluster first."
    exit 1
}

# Deploy multi-stage SmolLM3 training
echo "📚 Deploying multi-stage SmolLM3 training..."

# Create RayJob with environment=cluster to get the right settings
cat <<EOF | kubectl apply -f -
apiVersion: ray.io/v1
kind: RayJob
metadata:
  name: multistage-smollm3-$(date +%Y%m%d-%H%M%S)
  namespace: ray-cluster
spec:
  entrypoint: python train.py --mode=ray --config=configs/stage1_smollm_schedule.yaml.j2 --environment=cluster --steps=1000
  runtimeEnvYAML: |
    working_dir: "."
    pip:
      - torch>=2.0.0
      - transformers>=4.30.0
      - datasets>=2.14.0
      - numpy
      - tqdm
      - mlflow
      - einops
      - jinja2
      - pydantic>=2.0.0
    env_vars:
      PYTHONPATH: "/home/ray:\$PYTHONPATH"
      MLFLOW_TRACKING_URI: "http://mlflow-server.mlflow.svc.cluster.local:5000"
      MLFLOW_S3_ENDPOINT_URL: "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
      AWS_ACCESS_KEY_ID: "any"
      AWS_SECRET_ACCESS_KEY: "any"
  rayClusterSpec:
    rayVersion: '2.47.1'
    headGroupSpec:
      rayStartParams:
        dashboard-host: '0.0.0.0'
      template:
        spec:
          containers:
          - name: ray-head
            image: rayproject/ray:2.47.1-py311-gpu
            ports:
            - containerPort: 6379
              name: gcs-server
            - containerPort: 8265
              name: dashboard
            - containerPort: 10001
              name: client
            resources:
              limits:
                cpu: 4
                memory: 8Gi
              requests:
                cpu: 4
                memory: 8Gi
            volumeMounts:
            - mountPath: /fast
              name: fast-storage
          volumes:
          - name: fast-storage
            hostPath:
              path: /fast
              type: Directory
    workerGroupSpecs:
    - replicas: 1
      minReplicas: 1
      maxReplicas: 1
      groupName: gpu-workers
      rayStartParams: {}
      template:
        spec:
          containers:
          - name: ray-worker
            image: rayproject/ray:2.47.1-py311-gpu
            resources:
              limits:
                cpu: 8
                memory: 32Gi
                nvidia.com/gpu: 1
              requests:
                cpu: 8
                memory: 32Gi
                nvidia.com/gpu: 1
            volumeMounts:
            - mountPath: /fast
              name: fast-storage
          volumes:
          - name: fast-storage
            hostPath:
              path: /fast
              type: Directory
          runtimeClassName: nvidia
  shutdownAfterJobFinishes: false
  ttlSecondsAfterFinished: 3600
EOF

echo "✅ Multi-stage training job deployed!"
echo ""
echo "📊 Monitor progress:"
echo "  Ray Dashboard: http://<gpu-host>:31011"
echo "  MLflow: http://<gpu-host>:30500"
echo "  Grafana: http://<gpu-host>:30301"
echo ""
echo "📝 Check job status:"
echo "  kubectl get rayjob -n ray-cluster"
echo "  kubectl logs job/multistage-smollm3-* -n ray-cluster"
