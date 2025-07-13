#!/usr/bin/env bash
# Simple cluster monitor

export KUBECONFIG=~/.kube/microk8s-config

clear
echo "🔍 Cluster Monitor"
echo "=================="
date
echo ""

echo "📦 Nodes:"
kubectl get nodes
echo ""

echo "🎮 GPU Status:"
ssh <user>@<gpu-host> "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv" 2>/dev/null
echo ""

echo "💾 Storage (NAS):"
echo -n "MinIO: "
curl -s http://<nas-host>:9000/minio/health/live >/dev/null 2>&1 && echo "✓ Running" || echo "✗ Down"
echo -n "Redis: "
nc -zv <nas-host> 6379 >/dev/null 2>&1 && echo "✓ Running" || echo "✗ Down"
echo ""

echo "🚀 Ray Pods:"
kubectl get pods -n ray-cluster
echo ""

echo "📋 Recent Events:"
kubectl get events -n ray-cluster --sort-by='.lastTimestamp' | tail -5 | cut -c1-130
echo ""

echo "🌐 Services:"
echo "• Ray Dashboard: http://<gpu-host>:30265"
echo "• MinIO Console: http://<nas-host>:9001"
echo "• Ray Head:      <gpu-host>:30001"
echo ""

echo "💡 Commands:"
echo "• Watch pods:    watch -n 2 kubectl get pods -n ray-cluster"
echo "• Ray logs:      kubectl logs -n ray-cluster deployment/ray-head"
echo "• GPU usage:     watch -n 1 nvidia-smi"
echo "• Storage test:  kubectl logs -n storage storage-test"
