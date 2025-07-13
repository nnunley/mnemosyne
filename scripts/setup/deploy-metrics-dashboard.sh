#!/usr/bin/env bash
# Deploy metrics visualization dashboard

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🚀 Deploying Metrics Dashboard"
echo "============================="
echo ""

# Set kubeconfig
export KUBECONFIG=~/.kube/microk8s-config

# Create namespace
kubectl create namespace metrics-dashboard --dry-run=client -o yaml | kubectl apply -f -

# Deploy Grafana for visualization
cat << EOF | kubectl apply -f -
apiVersion: v1
kind: ConfigMap
metadata:
  name: grafana-config
  namespace: metrics-dashboard
data:
  grafana.ini: |
    [server]
    root_url = http://localhost:3000
    [security]
    admin_user = admin
    admin_password = metrics123
    [auth.anonymous]
    enabled = true
    org_role = Viewer
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: grafana
  namespace: metrics-dashboard
spec:
  replicas: 1
  selector:
    matchLabels:
      app: grafana
  template:
    metadata:
      labels:
        app: grafana
    spec:
      containers:
      - name: grafana
        image: grafana/grafana:latest
        ports:
        - containerPort: 3000
        env:
        - name: GF_INSTALL_PLUGINS
          value: "yesoreyeram-infinity-datasource"
        volumeMounts:
        - name: config
          mountPath: /etc/grafana
      volumes:
      - name: config
        configMap:
          name: grafana-config
---
apiVersion: v1
kind: Service
metadata:
  name: grafana
  namespace: metrics-dashboard
spec:
  type: NodePort
  ports:
  - port: 3000
    targetPort: 3000
    nodePort: 30300
  selector:
    app: grafana
EOF

# Deploy simple metrics API server
cat << EOF | kubectl apply -f -
apiVersion: v1
kind: ConfigMap
metadata:
  name: metrics-api-code
  namespace: metrics-dashboard
data:
  server.py: |
    from flask import Flask, jsonify, request
    from flask_cors import CORS
    import os
    import json
    from datetime import datetime

    app = Flask(__name__)
    CORS(app)

    # Import SeaweedFS storage
    import sys
    sys.path.append('/app')
    from infrastructure.seaweedfs_storage import SeaweedFSStorage

    storage = SeaweedFSStorage(
        endpoint_url="http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
    )

    @app.route('/api/metrics/<experiment>')
    def get_metrics(experiment):
        try:
            metrics = storage.get_latest_metrics(experiment)
            return jsonify(metrics)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route('/api/experiments')
    def list_experiments():
        # For now, return a static list
        return jsonify(["default", "test-experiment", "sedd-mercury-integration"])

    @app.route('/api/metrics/<experiment>/history')
    def get_metrics_history(experiment):
        try:
            files = storage.list_metrics(experiment)
            all_metrics = []
            for file in files[-10:]:  # Last 10 files
                try:
                    metrics = storage.load_metrics(file['key'])
                    all_metrics.extend(metrics if isinstance(metrics, list) else [metrics])
                except:
                    pass
            return jsonify(all_metrics)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    if __name__ == '__main__':
        app.run(host='0.0.0.0', port=5000)
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: metrics-api
  namespace: metrics-dashboard
spec:
  replicas: 1
  selector:
    matchLabels:
      app: metrics-api
  template:
    metadata:
      labels:
        app: metrics-api
    spec:
      containers:
      - name: api
        image: localhost:32000/sedd-ray-worker:latest
        command: ["python", "-m", "pip", "install", "flask", "flask-cors", "&&", "python", "/app/server.py"]
        ports:
        - containerPort: 5000
        volumeMounts:
        - name: api-code
          mountPath: /app/server.py
          subPath: server.py
      volumes:
      - name: api-code
        configMap:
          name: metrics-api-code
---
apiVersion: v1
kind: Service
metadata:
  name: metrics-api
  namespace: metrics-dashboard
spec:
  ports:
  - port: 5000
    targetPort: 5000
  selector:
    app: metrics-api
EOF

echo ""
echo "⏳ Waiting for deployments to be ready..."
kubectl wait --for=condition=available deployment/grafana -n metrics-dashboard --timeout=120s
kubectl wait --for=condition=available deployment/metrics-api -n metrics-dashboard --timeout=120s

echo ""
echo "✅ Metrics Dashboard deployed successfully!"
echo ""
echo "📊 Access Points:"
echo "  - Grafana Dashboard: http://${LINUX_HOST}:30300"
echo "  - Username: admin"
echo "  - Password: metrics123"
echo ""
echo "🔧 Next Steps:"
echo "  1. Access Grafana at http://${LINUX_HOST}:30300"
echo "  2. Add 'Infinity' data source pointing to: http://metrics-api:5000"
echo "  3. Create dashboards to visualize training metrics"
