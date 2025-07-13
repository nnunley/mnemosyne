#!/usr/bin/env bash
# Monitor hybrid cluster status

export KUBECONFIG=~/.kube/microk8s-config

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color
BLUE='\033[0;34m'

clear

echo -e "${BLUE}🔍 Hybrid Cluster Monitor${NC}"
echo "======================================"
echo ""

# Node Status
echo -e "${YELLOW}📦 Node Status:${NC}"
kubectl get nodes -o wide
echo ""

# GPU Status
echo -e "${YELLOW}🎮 GPU Resources:${NC}"
kubectl describe node ndn | grep -A 5 "nvidia.com/gpu:" | grep -v "^--"
echo ""
ssh <user>@<gpu-host> "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv" 2>/dev/null || echo "Cannot reach nvidia-smi"
echo ""

# Storage Status
echo -e "${YELLOW}💾 Storage Services (NAS):${NC}"
echo -n "MinIO: "
curl -s http://<nas-host>:9000/minio/health/live >/dev/null 2>&1 && echo -e "${GREEN}✓ Running${NC}" || echo -e "${RED}✗ Not accessible${NC}"
echo -n "Redis: "
nc -zv <nas-host> 6379 >/dev/null 2>&1 && echo -e "${GREEN}✓ Running${NC}" || echo -e "${RED}✗ Not accessible${NC}"
echo ""

# Ray Cluster Status
echo -e "${YELLOW}🚀 Ray Cluster:${NC}"
kubectl get pods -n ray-cluster -o wide
echo ""

# Pod Details
echo -e "${YELLOW}📊 Pod Status Details:${NC}"
kubectl get pods -n ray-cluster -o custom-columns=NAME:.metadata.name,STATUS:.status.phase,READY:.status.conditions[?(@.type=="Ready")].status,RESTARTS:.status.containerStatuses[0].restartCount,AGE:.metadata.creationTimestamp
echo ""

# Recent Events
echo -e "${YELLOW}📋 Recent Events:${NC}"
kubectl get events -n ray-cluster --sort-by='.lastTimestamp' | tail -5
echo ""

# Service Endpoints
echo -e "${YELLOW}🌐 Service Endpoints:${NC}"
kubectl get svc -n ray-cluster
echo ""
echo "Ray Dashboard: http://<gpu-host>:30265"
echo "MinIO Console: http://<nas-host>:9001"
echo ""

# Storage Test
echo -e "${YELLOW}🔗 Storage Connectivity Test:${NC}"
kubectl logs -n storage storage-test --tail=3 2>/dev/null || echo "Storage test pod not running"
echo ""

# Image Pull Progress
echo -e "${YELLOW}⏳ Image Pull Status:${NC}"
kubectl get events --all-namespaces | grep Pulling | tail -5
echo ""

# Quick Health Summary
echo -e "${BLUE}📈 Health Summary:${NC}"
echo -n "• Kubernetes API: "
kubectl version --short >/dev/null 2>&1 && echo -e "${GREEN}✓${NC}" || echo -e "${RED}✗${NC}"
echo -n "• GPUs Available: "
kubectl describe node | grep -q "nvidia.com/gpu:.*2" && echo -e "${GREEN}✓ 2 GPUs${NC}" || echo -e "${RED}✗${NC}"
echo -n "• Ray Pods Running: "
RUNNING_PODS=$(kubectl get pods -n ray-cluster --field-selector=status.phase=Running -o name | wc -l)
TOTAL_PODS=$(kubectl get pods -n ray-cluster -o name | wc -l)
echo "$RUNNING_PODS/$TOTAL_PODS"
echo ""

echo "======================================"
echo "Press Ctrl+C to exit"
echo "Refreshing every 30 seconds..."
