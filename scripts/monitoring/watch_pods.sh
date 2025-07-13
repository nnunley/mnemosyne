#!/usr/bin/env bash
# Watch pod status in real-time

export KUBECONFIG=~/.kube/microk8s-config

echo "👀 Watching Ray Cluster Pods (Ctrl+C to exit)"
echo "============================================"
echo ""

# Watch pods with more details
watch -n 2 "
echo '🚀 Ray Cluster Pods:'
kubectl get pods -n ray-cluster -o wide
echo ''
echo '📊 Pod Conditions:'
kubectl get pods -n ray-cluster -o jsonpath='{range .items[*]}{.metadata.name}{\"\\t\"}{.status.phase}{\"\\t\"}{.status.conditions[?(@.type==\"Ready\")].status}{\"\\t\"}{.status.containerStatuses[0].state}{\"\\n\"}{end}' | column -t
echo ''
echo '💾 Storage Test:'
kubectl logs -n storage storage-test --tail=2 2>/dev/null
echo ''
echo '🎮 GPU Usage:'
ssh <user>@<gpu-host> 'nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader' 2>/dev/null
"
